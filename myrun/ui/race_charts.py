"""Plotly figures for the race log's progress view. Pure: frames in, figure out.

Colours come from the theme (see theme.style): no trace sets its own."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from myrun import fmt
from myrun.ui import theme

HEIGHT = 320


def _clock_axis(fig: go.Figure, values, title: str) -> None:
    ticks, labels = fmt.duration_ticks(values)
    extra = {"tickmode": "array", "tickvals": ticks, "ticktext": labels} if ticks else {}
    fig.update_yaxes(title_text=title, autorange="reversed", **extra)


def _pace_text(seconds_per_km) -> list[str]:
    return [fmt.duration(v) for v in seconds_per_km]


# Road first, so the theme's first colour is the road's on every chart; a symbol per type,
# because colour alone should not carry it.
_TYPE_SYMBOLS = (("road", "circle"), ("trail", "diamond"), ("mixed", "square"), ("other", "cross"))


def _by_type(frame: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    """(type, marker symbol, rows) for the types present, in a fixed order."""
    kinds = frame["type"].fillna("").replace("", "other")
    kinds = kinds.where(kinds.isin([k for k, _ in _TYPE_SYMBOLS]), "other")
    return [(kind, symbol, frame[kinds == kind]) for kind, symbol in _TYPE_SYMBOLS
            if (kinds == kind).any()]


def distance_history(history: pd.DataFrame) -> go.Figure:
    """One distance over the years: every race, and the best so far as a step line. The
    time axis is upside down, so higher is faster."""
    history = history.sort_values("date")
    best = history["time_s"].cummin()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(history["date"]), y=list(history["time_s"]), mode="lines+markers", name="Race",
        customdata=list(zip(history["name"], [fmt.duration(v) for v in history["time_s"]],
                            _pace_text(history["pace_s_per_km"]))),
        hovertemplate="%{customdata[0]}<br>%{x|%d %b %Y}<br>%{customdata[1]}, "
                      "%{customdata[2]} /km<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(history["date"]), y=list(best), mode="lines", name="Best so far",
                             line={"shape": "hv", "dash": "dot"}, hoverinfo="skip"))
    records = history[history["is_best"] | (history["time_s"] == history["time_s"].min())]
    fig.add_trace(go.Scatter(
        x=list(records["date"]), y=list(records["time_s"]), mode="markers+text", name="Personal best",
        marker={"size": 13, "symbol": "star"}, textposition="top center", hoverinfo="skip",
        # only the standing best is labelled: the earlier ones crowd each other on a phone
        text=[fmt.duration(v) if v == history["time_s"].min() else "" for v in records["time_s"]]))
    theme.style(fig, height=HEIGHT)
    _clock_axis(fig, history["time_s"], "Official time")
    fig.update_xaxes(title_text=None)
    return fig


def _pace_points(labels: list[str], paces, texts: list[str], hover: list[str], height: int) -> go.Figure:
    """A few paces side by side as labelled points on a line; higher is faster."""
    fig = go.Figure(go.Scatter(
        x=labels, y=list(paces), mode="lines+markers+text", text=texts, textposition="top center",
        marker={"size": 11}, customdata=hover, hovertemplate="%{x}<br>%{customdata}<extra></extra>"))
    theme.style(fig, height=height)
    _pace_axis(fig, paces)
    fig.update_xaxes(title_text=None, type="category")
    return fig


def _pace_axis(fig: go.Figure, paces) -> None:
    """A pace axis with a few round labels, however close together the paces are."""
    low, high = min(paces), max(paces)
    pad = max((high - low) * 0.35, 6)
    step = next(s for s in (5, 10, 15, 30, 60, 120) if (high - low + 2 * pad) / s <= 5)
    ticks = [t for t in range(0, int(high + pad) + step, step) if low - pad * 1.6 <= t <= high + pad]
    fig.update_yaxes(title_text="Pace (min/km)", range=[high + pad, low - pad * 1.6],
                     tickmode="array", tickvals=ticks, ticktext=[fmt.duration(t) for t in ticks])


def edition_paces(series: pd.DataFrame) -> go.Figure:
    """One race over its editions, as pace, so a year with a longer course compares fairly.
    Each point carries its finish time, or its pace when the course length changed (the
    times would then contradict the heights)."""
    series = series[series["pace_s_per_km"].notna()]
    paces = _pace_text(series["pace_s_per_km"])
    times = [fmt.duration(v) for v in series["time_s"]]
    same = series["distance_km"].max() - series["distance_km"].min() <= 0.03 * series["distance_km"].min()
    return _pace_points(
        [f"{d:%Y}" for d in series["date"]], list(series["pace_s_per_km"]),
        times if same else [f"{pace} /km" for pace in paces],
        [f"{time}, {pace} /km, {km:g} km" for time, pace, km in zip(times, paces, series["distance_km"])],
        HEIGHT - 60)


def field_position(each: pd.DataFrame, yearly: pd.DataFrame, column: str) -> go.Figure:
    """Finishing position as a share of the field, per race, with the yearly median. The
    axis is upside down: the front of the field is at the top."""
    each = each[each[column].notna()]
    yearly = yearly[yearly[column].notna()]
    fig = go.Figure()
    for kind, symbol, group in _by_type(each):
        fig.add_trace(go.Scatter(
            x=list(group["date"]), y=list(group[column]), mode="markers", name=kind.capitalize(),
            marker={"symbol": symbol, "size": 8}, customdata=list(group["name"]),
            hovertemplate="%{customdata}<br>%{x|%d %b %Y}<br>top %{y:.1f} %<extra></extra>"))
    if len(yearly):
        fig.add_trace(go.Scatter(
            x=[pd.Timestamp(int(y), 7, 1) for y in yearly["year"]], y=list(yearly[column]),
            mode="lines+markers", name="Median of the year", line={"dash": "dot"},
            hovertemplate="%{x|%Y}<br>median top %{y:.1f} %<extra></extra>"))
    theme.style(fig, height=HEIGHT)
    fig.update_yaxes(title_text="Top % of finishers", autorange="reversed", ticksuffix=" %")
    fig.update_xaxes(title_text=None)
    return fig


def effort_pace(efforts: pd.DataFrame) -> go.Figure:
    """Races with climb on one scale: pace per flat-equivalent kilometre. `efforts` carries
    a `type` column; road and trail get their own colour and symbol."""
    efforts = efforts[efforts["effort_pace_s_per_km"].notna()]
    fig = go.Figure()
    for kind, symbol, group in _by_type(efforts):
        fig.add_trace(go.Scatter(
            x=list(group["date"]), y=list(group["effort_pace_s_per_km"]), mode="markers",
            name=kind.capitalize(), marker={"size": 10, "symbol": symbol},
            customdata=list(zip(group["name"], group["km"], group["climb_m"],
                                _pace_text(group["effort_pace_s_per_km"]),
                                _pace_text(group["pace_s_per_km"]))),
            hovertemplate="%{customdata[0]}<br>%{x|%d %b %Y}<br>%{customdata[1]:g} km, "
                          "%{customdata[2]:.0f} m up<br>effort pace %{customdata[3]} /km "
                          "(real %{customdata[4]})<extra></extra>"))
    theme.style(fig, height=HEIGHT - 40)
    _clock_axis(fig, efforts["effort_pace_s_per_km"], "Effort pace (min/km)")
    fig.update_xaxes(title_text=None)
    return fig


def split_difference(pacing: pd.DataFrame) -> go.Figure:
    """Second half against first half per race, as a share of the first half, so a 5 km and
    a half marathon compare: above zero the race slowed."""
    fig = go.Figure(go.Bar(
        x=list(pacing["date"]), y=list(pacing["split_diff_pct"]),
        customdata=list(zip(pacing["name"], pacing["split_diff_s"])),
        hovertemplate="%{customdata[0]}<br>%{x|%d %b %Y}<br>second half %{y:+.1f} % "
                      "(%{customdata[1]:+.0f} s)<extra></extra>"))
    theme.style(fig, height=HEIGHT - 60)
    fig.update_yaxes(title_text="Second half against first (%)", zeroline=True, ticksuffix=" %")
    fig.update_xaxes(title_text=None)
    return fig


def segment_paces(segments: list[dict]) -> go.Figure:
    """One race's pace per segment between timing mats."""
    paces = [s["pace_s_per_km"] for s in segments]
    texts = _pace_text(paces)
    return _pace_points([f"{s['from_km']:g} to {s['to_km']:g} km" for s in segments], paces, texts,
                        [f"{fmt.duration(s['seconds'])}, {text} /km" for s, text in zip(segments, texts)],
                        220)


def against_expected(frame: pd.DataFrame, x: str) -> go.Figure:
    """Each race's time against the time expected from earlier races, in percent, over `x`:
    the date, or the temperature at the start. Like every chart of the view, higher is
    faster: the axis is upside down, slower than expected is below the line."""
    frame = frame[frame["diff_pct"].notna() & frame[x].notna()]
    hover = "%{customdata[0]}<br>%{customdata[1]}<br>%{y:+.1f} % against expected<extra></extra>"
    fig = go.Figure(go.Scatter(
        x=list(frame[x]), y=list(frame["diff_pct"]), mode="markers", marker={"size": 9},
        customdata=list(zip(frame["name"], frame["detail"])), hovertemplate=hover))
    theme.style(fig, height=HEIGHT - 40)
    fig.add_hline(y=0, line_width=1, line_dash="dot")
    fig.update_yaxes(title_text="Against expected (up = faster)", ticksuffix=" %",
                     autorange="reversed")
    fig.update_xaxes(title_text="Temperature at the start (°C)" if x == "temp_c" else None)
    return fig


# The goal is a plain line; each earlier race has its own marker and dash, since colour alone
# should not tell them apart.
_COMPARED = (("circle", "solid"), ("diamond", "dash"), ("square", "dot"), ("cross", "dashdot"))


def plan_paces(labels: list[str], lines: list[tuple[str, list[float]]]) -> go.Figure:
    """Pace per part of a goal (the first line) and of earlier races; higher is faster."""
    fig = go.Figure()
    for (name, paces), (symbol, dash) in zip(lines, _COMPARED):
        fig.add_trace(go.Scatter(
            x=labels, y=list(paces), mode="lines+markers", name=name,
            line={"dash": dash, "width": 2 if fig.data else 3}, marker={"symbol": symbol, "size": 8},
            customdata=_pace_text(paces), hovertemplate="%{customdata} /km"))
    theme.style(fig, height=HEIGHT)
    _pace_axis(fig, [p for _, paces in lines for p in paces])
    fig.update_xaxes(title_text=None, type="category")
    fig.update_layout(hovermode="x unified")
    return fig
