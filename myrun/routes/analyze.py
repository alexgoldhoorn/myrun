"""Analyze one route: clean, resample, terrain heights, sections, totals; save outputs.

Phase 1 of the route-analyzer spec: no OSM surface and no personal time prediction yet.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from myrun.config import Config, load_config
from myrun.routes import dem as dem_mod
from myrun.routes.profile import (BIN_LABELS, HYSTERESIS_M, bin_shares, climb_totals,
                                  grade_pct, sections, smooth, window_grade)
from myrun.routes.track import DEFAULT_STEP_M, Track, clean, resample

# Chosen (by Claude): when the DEM and the recorded heights disagree on D+ by more than this
# share, the report says so, because one of them is off on this route.
DPLUS_DISAGREE = 0.15
# Chosen (by Claude) from the race-log check: Copernicus is a surface model, so in towns it
# counts buildings and bridges as terrain (Barcelona Marathon: 691 m D+ against 153 m recorded
# and 150 m official). When recorded heights exist and the DEM's D+ is this far above them,
# the recorded heights are used. On 15 trail races the gap was at most +14 % (Ibiza day 1).
DSM_FALLBACK = 0.25
# Chosen (by Claude): the "last km" profile in the summary.
FINISH_KM = 5.0


@dataclass
class Analysis:
    track: Track
    step_m: float
    dem_name: str                  # "copernicus-glo30", or "recorded" when no DEM was used
    attribution: str
    points: pd.DataFrame           # dist_m, lat, lon, ele_raw, ele_dem, ele (smoothed, used)
    sections: pd.DataFrame
    summary: dict
    notes: list[str] = field(default_factory=list)
    files: dict[str, Path] = field(default_factory=dict)


def analyze(track: Track, *, step_m: float = DEFAULT_STEP_M, dem: str = "copernicus",
            cfg: Config | None = None) -> Analysis:
    cfg = cfg or load_config()
    points = resample(clean(track), step_m)
    notes: list[str] = []
    source = dem_mod.get_source(dem, cfg.cache_dir)
    points["ele_dem"] = source.heights(points["lat"], points["lon"]) if source else np.nan
    dem_ok = source is not None and points["ele_dem"].notna().mean() >= 0.9
    if source is not None and not dem_ok:
        notes.append(f"{source.name} covers only {points['ele_dem'].notna().mean():.0%} of the "
                     "route; recorded heights used instead")
    if dem_ok and points["ele_raw"].notna().mean() >= 0.9:
        dem_up = climb_totals(smooth(points["ele_dem"].to_numpy(), step_m))[0]
        rec_up = climb_totals(smooth(points["ele_raw"].to_numpy(), step_m))[0]
        if rec_up > 0 and (dem_up - rec_up) / rec_up > DSM_FALLBACK:
            dem_ok = False
            notes.append(f"{source.name} gives {dem_up:.0f} m D+ against {rec_up:.0f} m recorded; "
                         "the DEM is a surface model and counts buildings, bridges or trees in "
                         "places, so the recorded heights are used")
    if dem_ok:
        base, dem_name, attribution = points["ele_dem"], source.name, source.attribution
    elif points["ele_raw"].notna().any():
        base, dem_name, attribution = points["ele_raw"], "recorded", ""
    else:
        raise ValueError(f"{track.name}: no heights (the input has none and no DEM was usable)")
    points["ele"] = smooth(base.to_numpy(), step_m)

    secs = sections(points, step_m)
    ele = points["ele"].to_numpy()
    grade = grade_pct(ele, step_m)
    up, down = climb_totals(ele)
    raw_up, raw_down = climb_totals(smooth(points["ele_raw"].to_numpy(), step_m))
    total_km = points["dist_m"].iat[-1] / 1000.0
    wg = window_grade(ele, step_m)
    climbs = secs[secs["type"] == "climb"]
    descents = secs[secs["type"] == "descent"]

    summary = {
        "distance_km": total_km,
        "d_plus_m": up,
        "d_minus_m": down,
        "d_plus_recorded_m": raw_up,
        "d_minus_recorded_m": raw_down,
        "min_ele_m": float(np.nanmin(ele)),
        "max_ele_m": float(np.nanmax(ele)),
        "d_plus_per_km": up / total_km if total_km else float("nan"),
        "climbs": len(climbs),
        "descents": len(descents),
        "max_up_pct": float(wg.max()),
        "max_down_pct": float(wg.min()),
        "bins_km": bin_shares(grade, step_m),
    }
    if len(climbs):
        big = climbs.loc[climbs["d_plus_m"].idxmax()]
        summary["biggest_climb"] = big.to_dict()
    if len(descents):
        big = descents.loc[descents["d_minus_m"].idxmax()]
        summary["biggest_descent"] = big.to_dict()
    finish = points["dist_m"] >= points["dist_m"].iat[-1] - FINISH_KM * 1000
    if total_km > 2 * FINISH_KM:
        fin = ele[finish.to_numpy()]
        fup, fdown = climb_totals(fin)
        summary["finish"] = {"km": FINISH_KM, "d_plus_m": fup, "d_minus_m": fdown}

    if dem_ok and np.isfinite(raw_up) and up > 0 and abs(raw_up - up) / up > DPLUS_DISAGREE:
        notes.append(f"recorded heights give {raw_up:.0f} m D+ against {up:.0f} m from the DEM "
                     f"({(raw_up - up) / up:+.0%}); one of the two is off on this route")
    return Analysis(track, step_m, dem_name, attribution, points, secs, summary, notes)


def slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:60] or "route"


def save(analysis: Analysis, out_dir: Path | None = None, *, cfg: Config | None = None,
         plot: bool = True) -> dict[str, Path]:
    """Write sections.csv, the resampled route with terrain heights (route.gpx) and the
    profile plot (profile.png) to `out_dir`, default `<cache_dir>/routes/<name>/`."""
    import gpxpy.gpx

    cfg = cfg or load_config()
    out = Path(out_dir) if out_dir else cfg.cache_dir / "routes" / slug(analysis.track.name)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}

    files["sections"] = out / "sections.csv"
    analysis.sections.round(3).to_csv(files["sections"], index=False)

    gpx = gpxpy.gpx.GPX()
    gtrack = gpxpy.gpx.GPXTrack(name=analysis.track.name)
    segment = gpxpy.gpx.GPXTrackSegment()
    for lat, lon, ele in analysis.points[["lat", "lon", "ele"]].itertuples(index=False):
        segment.points.append(gpxpy.gpx.GPXTrackPoint(lat, lon, elevation=round(float(ele), 1)))
    gtrack.segments.append(segment)
    gpx.tracks.append(gtrack)
    files["gpx"] = out / "route.gpx"
    files["gpx"].write_text(gpx.to_xml())

    if plot:
        from myrun.routes.plot import profile_png
        s = analysis.summary
        title = (f"{analysis.track.name} · {s['distance_km']:.1f} km · "
                 f"D+ {s['d_plus_m']:.0f} m · D- {s['d_minus_m']:.0f} m ({analysis.dem_name})")
        files["profile"] = profile_png(analysis.points, analysis.sections, analysis.step_m,
                                       out / "profile.png", title, analysis.attribution)
    analysis.files = files
    return files


def _km(value: float) -> str:
    return f"{value:.1f}"


def report(analysis: Analysis) -> str:
    """Plain-text summary and section table, for chat and notes."""
    s = analysis.summary
    lines = [f"Route: {analysis.track.name}",
             f"Source: {analysis.track.source} · step {analysis.step_m:g} m · heights: "
             f"{analysis.dem_name} (smoothed, D+ counted with a {HYSTERESIS_M:g} m threshold)",
             "",
             f"Distance {s['distance_km']:.2f} km · D+ {s['d_plus_m']:.0f} m · "
             f"D- {s['d_minus_m']:.0f} m · {s['d_plus_per_km']:.0f} m/km · "
             f"{s['min_ele_m']:.0f}-{s['max_ele_m']:.0f} m"]
    if np.isfinite(s["d_plus_recorded_m"]) and analysis.dem_name != "recorded":
        lines.append(f"Recorded heights: D+ {s['d_plus_recorded_m']:.0f} m · "
                     f"D- {s['d_minus_recorded_m']:.0f} m")
    lines.append(f"Steepest 100 m: up {s['max_up_pct']:.0f} %, down {s['max_down_pct']:.0f} %")
    if "biggest_climb" in s:
        c = s["biggest_climb"]
        lines.append(f"Biggest climb: km {_km(c['from_km'])}-{_km(c['to_km'])}, "
                     f"{c['length_km']:.1f} km, +{c['d_plus_m']:.0f} m at "
                     f"{c['avg_grade_pct']:.0f} % (max {c['max_up_pct']:.0f} %)")
    if "biggest_descent" in s:
        d = s["biggest_descent"]
        lines.append(f"Biggest descent: km {_km(d['from_km'])}-{_km(d['to_km'])}, "
                     f"{d['length_km']:.1f} km, -{d['d_minus_m']:.0f} m at "
                     f"{d['avg_grade_pct']:.0f} % (max {d['max_down_pct']:.0f} %)")
    if "finish" in s:
        f = s["finish"]
        lines.append(f"Last {f['km']:g} km: +{f['d_plus_m']:.0f} m / -{f['d_minus_m']:.0f} m")
    total = s["distance_km"]
    for direction in ("up", "down"):
        parts = [f"{label}% {s['bins_km'][f'{direction} {label}'] / total:.0%}"
                 for label in BIN_LABELS if s["bins_km"][f"{direction} {label}"] > 0]
        lines.append(f"Distance share {direction}: " + ", ".join(parts))
    for note in analysis.notes:
        lines.append(f"Note: {note}")

    lines += ["", "Sections (km, type, length, D+/D-, avg / max gradient over 100 m):"]
    for _, r in analysis.sections.iterrows():
        steep = (f"max {r['max_up_pct']:.0f} %" if r["type"] == "climb" else
                 f"max {r['max_down_pct']:.0f} %" if r["type"] == "descent" else
                 f"{r['max_down_pct'] + 0:.0f}/+{r['max_up_pct'] + 0:.0f} %")
        lines.append(f"- {r['from_km']:5.1f}-{r['to_km']:5.1f} {r['type']:<7} "
                     f"{r['length_km']:4.1f} km  +{abs(r['d_plus_m']):.0f}/-{abs(r['d_minus_m']):.0f} m  "
                     f"{r['avg_grade_pct']:+.0f} %  {steep}")
    lines += ["", "Not yet in this version: surface/trail type (OSM) and personal predicted times."]
    if analysis.files:
        lines.append("Files: " + ", ".join(f"{k} {v}" for k, v in analysis.files.items()))
    if analysis.attribution:
        lines.append(analysis.attribution)
    return "\n".join(lines)
