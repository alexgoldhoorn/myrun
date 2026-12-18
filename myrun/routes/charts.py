"""Interactive route charts (Plotly) for the dashboard: the profile and the map.

Same colours as the PNG in plot.py: climbs warm, descents cool, darker when steeper; the
trail-type strip from smooth (grey) to rough (brown).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from myrun.routes.plot import COLOUR_WINDOW_M, DOWN_COLOURS, TYPE_COLOURS, UP_COLOURS
from myrun.routes.profile import BIN_LABELS, GRADE_BINS, grade_pct

BAR_M = 50.0        # chosen (by Claude): one bar per 50 m keeps 100 km routes at 2000 bars
GRADE_NAMES = {i: label for i, label in enumerate(BIN_LABELS)}


def _step(points: pd.DataFrame) -> float:
    d = np.diff(points["dist_m"].to_numpy())
    return float(np.median(d)) if len(d) else 10.0


def binned(points: pd.DataFrame) -> pd.DataFrame:
    """Points every BAR_M with the gradient over COLOUR_WINDOW_M, its colour and bin."""
    step = _step(points)
    ele = points["ele"].to_numpy()
    step_grade = grade_pct(ele, step)                    # one per step: n - 1 values
    step_grade = np.append(step_grade, step_grade[-1:] if len(step_grade) else [0.0])
    grade = pd.Series(step_grade).rolling(
        max(1, int(round(COLOUR_WINDOW_M / step))), center=True, min_periods=1).mean().to_numpy()
    every = max(1, int(round(BAR_M / step)))
    idx = np.arange(0, len(points), every)
    out = pd.DataFrame({"km": points["dist_m"].to_numpy()[idx] / 1000.0, "ele": ele[idx],
                        "grade": grade[idx], "lat": points["lat"].to_numpy()[idx],
                        "lon": points["lon"].to_numpy()[idx]})
    out["bin"] = np.digitize(np.abs(out["grade"]), GRADE_BINS[1:-1])
    out["colour"] = [(UP_COLOURS if g >= 0 else DOWN_COLOURS)[b]
                     for g, b in zip(out["grade"], out["bin"])]
    for col in ("trail_type", "surface"):
        out[col] = points[col].to_numpy()[idx] if col in points else "unknown"
    from myrun.routes.effort import point_pace
    pace = point_pace(points)
    out["pace"] = pace[idx] if pace is not None else np.nan
    out["hr"] = points["hr"].to_numpy()[idx] if "hr" in points else np.nan
    return out


def _pace_text(p: float) -> str:
    if not np.isfinite(p) or p <= 0 or p > 60:
        return ""
    m, s_ = int(p), int(round((p - int(p)) * 60))
    m, s_ = (m + 1, 0) if s_ == 60 else (m, s_)
    return f"<br>{m}:{s_:02d} /km"


LABELS_MAX = 6        # chosen (by Claude): more labels than this overlap on a phone
LABEL_MIN_M = 25.0    # and smaller climbs are noise at route scale


def _labelled(sections: pd.DataFrame):
    """The climbs and descents worth a label: the biggest LABELS_MAX of at least LABEL_MIN_M."""
    hills = sections[sections["type"] != "flat"]
    gain = np.where(hills["type"] == "climb", hills["d_plus_m"], hills["d_minus_m"])
    hills = hills.assign(_gain=gain)
    return hills[hills["_gain"] >= LABEL_MIN_M].nlargest(LABELS_MAX, "_gain").itertuples()


def profile_figure(points: pd.DataFrame, sections: pd.DataFrame | None = None,
                   marks: list[dict] | None = None, spans: list[dict] | None = None) -> go.Figure:
    """Height profile coloured by gradient, with the sections' labels, dashed lines at
    `marks` ({km, name}) and shaded `spans` ({from_km, to_km, label, kind}: kind "slow" for a
    stretch your runs found slow, "note" for one of your trail notes)."""
    b = binned(points)
    lo, hi = float(np.nanmin(b["ele"])), float(np.nanmax(b["ele"]))
    base = lo - max(10.0, 0.05 * (hi - lo))
    width = BAR_M / 1000.0
    strip = "trail_type" in points
    fig = make_subplots(rows=2 if strip else 1, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.9, 0.1] if strip else [1.0])
    hover = ("km %{x:.2f}<br>%{customdata[0]:.0f} m · %{customdata[1]:+.1f} %"
             "<br>%{customdata[2]}, %{customdata[3]}%{customdata[4]}%{customdata[5]}<extra></extra>")
    effort = [_pace_text(p) + (f" · HR {h:.0f}" if np.isfinite(h) else "")
              for p, h in zip(b["pace"], b["hr"])]
    custom = np.column_stack([b["ele"], b["grade"], b["trail_type"], b["surface"],
                              effort, [""] * len(b)])
    fig.add_trace(go.Bar(x=b["km"] + width / 2, y=b["ele"] - base, base=base, width=width,
                         marker=dict(color=b["colour"], line=dict(width=0)), customdata=custom,
                         hovertemplate=hover, showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=b["km"], y=b["ele"], mode="lines", line=dict(color="#333", width=1),
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    if "ele_raw" in points and points["ele_raw"].notna().any():
        fig.add_trace(go.Scatter(x=points["dist_m"] / 1000.0, y=points["ele_raw"], mode="lines",
                                 name="recorded height", hoverinfo="skip",
                                 line=dict(color="#888", width=1, dash="dot")), row=1, col=1)
    if sections is not None and len(sections):
        for s in _labelled(sections):
            label = f"+{s.d_plus_m:.0f}" if s.type == "climb" else f"-{s.d_minus_m:.0f}"
            fig.add_annotation(x=(s.from_km + s.to_km) / 2, y=max(s.ele_from_m, s.ele_to_m),
                               text=f"{label} m · {s.avg_grade_pct:+.0f}%", showarrow=False,
                               yshift=12, font=dict(size=10), row=1, col=1)
    for sp in spans or []:
        colour = "rgba(214,39,40,0.12)" if sp.get("kind") == "slow" else "rgba(31,119,180,0.12)"
        fig.add_vrect(x0=sp["from_km"], x1=max(sp["to_km"], sp["from_km"] + 0.05), fillcolor=colour,
                      line_width=0, layer="below", row=1, col=1)
        fig.add_annotation(x=sp["from_km"], y=1.0, yref="paper", yanchor="bottom", xanchor="left",
                           text=str(sp.get("label", ""))[:28], showarrow=False,
                           font=dict(size=9, color="#a33" if sp.get("kind") == "slow" else "#1f5f8b"))
    for m in marks or []:
        fig.add_vline(x=m["km"], line=dict(color="#555", width=1, dash="dash"), row=1, col=1)
        fig.add_annotation(x=m["km"], y=1.0, yref="paper", text=m["name"][:18], showarrow=False,
                           textangle=-90, xanchor="right", yanchor="top", font=dict(size=10))
    if strip:
        for t, colour in TYPE_COLOURS.items():
            m = b["trail_type"] == t
            if m.any():
                fig.add_trace(go.Bar(x=b.loc[m, "km"] + width / 2, y=np.ones(m.sum()), width=width,
                                     marker=dict(color=colour, line=dict(width=0)), name=t,
                                     legendgroup="type", hovertemplate=f"{t}<extra></extra>"),
                              row=2, col=1)
        fig.update_yaxes(visible=False, row=2, col=1)
    fig.update_yaxes(title_text="m", range=[base, hi + 0.12 * (hi - base)], row=1, col=1)
    fig.update_xaxes(title_text="km", row=2 if strip else 1, col=1)
    fig.update_layout(bargap=0, barmode="overlay", height=420, hovermode="closest",
                      legend=dict(orientation="h", y=-0.25), margin=dict(t=20, b=10))
    return fig


def _runs(values: pd.Series):
    """(start, end) index pairs of runs of equal values (end inclusive, overlapping by one)."""
    v = values.to_numpy()
    start = 0
    for i in range(1, len(v) + 1):
        if i == len(v) or v[i] != v[start]:
            yield v[start], start, min(i, len(v) - 1)
            start = i


def map_figure(points: pd.DataFrame, colour_by: str = "trail_type") -> go.Figure:
    """The route on an OpenStreetMap base, one trace per class with gaps between runs."""
    b = binned(points)
    if colour_by == "grade":
        key = b["colour"]
        names = {c: f"climb {BIN_LABELS[i]}" for i, c in enumerate(UP_COLOURS)}
        names.update({c: f"descent {BIN_LABELS[i]}" for i, c in enumerate(DOWN_COLOURS)})
        names[UP_COLOURS[0]] = f"flat {BIN_LABELS[0]}"
        colours = {c: c for c in names}
    else:
        key = b["trail_type"]
        names = {t: t for t in TYPE_COLOURS}
        colours = dict(TYPE_COLOURS, unknown="#9a9a9a")
    lines: dict[str, tuple[list, list, list]] = {}
    for value, i, j in _runs(key):
        lat, lon, text = lines.setdefault(value, ([], [], []))
        lat += list(b["lat"].iloc[i:j + 1]) + [None]
        lon += list(b["lon"].iloc[i:j + 1]) + [None]
        text += [f"km {k:.1f} · {e:.0f} m" for k, e in zip(b["km"].iloc[i:j + 1],
                                                          b["ele"].iloc[i:j + 1])] + [None]
    fig = go.Figure()
    for value in sorted(lines, key=lambda v: list(names).index(v) if v in names else 99):
        lat, lon, text = lines[value]
        fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines", name=names.get(value, value),
                                    line=dict(width=4, color=colours.get(value, value)),
                                    text=text, hovertemplate="%{text}<extra>%{fullData.name}</extra>"))
    fig.add_trace(go.Scattermap(lat=[b["lat"].iat[0], b["lat"].iat[-1]],
                                lon=[b["lon"].iat[0], b["lon"].iat[-1]], mode="markers+text",
                                marker=dict(size=11, color=["#1a9850", "#222"]),
                                text=["start", "finish"], textposition="top right",
                                showlegend=False, hoverinfo="skip"))
    lat0, lat1 = float(b["lat"].min()), float(b["lat"].max())
    lon0, lon1 = float(b["lon"].min()), float(b["lon"].max())
    span = max(lat1 - lat0, (lon1 - lon0) * np.cos(np.radians((lat0 + lat1) / 2)), 1e-3)
    zoom = float(np.clip(np.log2(360.0 / span) - 1.3, 3, 16))
    fig.update_layout(map=dict(style="open-street-map", zoom=zoom,
                               center=dict(lat=(lat0 + lat1) / 2, lon=(lon0 + lon1) / 2)),
                      height=460, margin=dict(t=0, b=0, l=0, r=0),
                      legend=dict(orientation="h", y=-0.02))
    return fig
