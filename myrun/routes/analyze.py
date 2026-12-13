"""Analyze one route: clean, resample, terrain heights, sections, totals; save outputs.

Phase 1 of the route-analyzer spec: no OSM surface and no personal time prediction yet.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from myrun.config import Config, load_config
from myrun.routes import dem as dem_mod
from myrun.routes import effort as effort_mod
from myrun.routes import osm as osm_mod
from myrun.routes import store
from myrun.routes import surface as surface_mod
from myrun.routes.osm import OSM_ATTRIBUTION
from myrun.routes.profile import (BIN_LABELS, HYSTERESIS_M, bin_shares, climb_totals,
                                  grade_pct, sections, smooth, window_grade)
from myrun.routes.track import DEFAULT_STEP_M, Track, clean, from_activity, from_gpx, resample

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
            surface: bool = True, cfg: Config | None = None) -> Analysis:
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
    if surface:
        points, secs = _add_surface(points, secs, step_m, summary, notes, cfg)
        if "surface" in summary:
            attribution = "; ".join(a for a in (attribution, OSM_ATTRIBUTION) if a)
    eff = effort_mod.section_effort(points, secs)
    if eff is not None:
        secs = pd.concat([secs, eff], axis=1)
        summary["effort"] = effort_mod.totals(points)
    if track.waypoints:
        from myrun.routes.plan import waypoint_km
        summary["waypoints"] = waypoint_km(points, track.waypoints)
    return Analysis(track, step_m, dem_name, attribution, points, secs, summary, notes)


def _add_surface(points, secs, step_m, summary, notes, cfg):
    """Trail type, surface and technicality from OSM; on any failure a note, never a guess."""
    rules = surface_mod.load_rules(str(cfg.surface_rules) if cfg.surface_rules else None)
    url = cfg.valhalla_url or surface_mod.DEFAULT_VALHALLA_URL
    tags_path = cfg.osm_way_tags or osm_mod.default_path(cfg.cache_dir)
    if not Path(tags_path).is_file():
        notes.append(f"surface skipped: no OSM way tags at {tags_path} "
                     "(run `python -m myrun.routes osm-tags --pbf <extract>`)")
        return points, secs
    try:
        matched = surface_mod.match(points, url)
    except surface_mod.ValhallaError as exc:
        notes.append(f"surface skipped: {exc}")
        return points, secs
    tags = osm_mod.load_way_tags(tags_path, matched["way_id"])
    points = surface_mod.classify(points, matched, tags, step_m, rules)
    secs = pd.concat([secs, surface_mod.section_surface(points, secs, rules)], axis=1)
    summary["surface"] = surface_mod.route_surface(points, step_m)
    if summary["surface"]["matched_share"] < 0.9:
        notes.append(f"only {summary['surface']['matched_share']:.0%} of the route matched an "
                     "OSM way; the rest is unknown (off the map, or GPS too far off)")
    return points, secs


def slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:60] or "route"


def _default_dir(analysis: Analysis, cfg: Config) -> Path:
    """`<cache_dir>/routes/<slug>`; activities carry their id (run names repeat). A folder of
    the same route (same activity, or same GPX content) is reused; another route with the
    same name gets -2, -3 ..."""
    name = analysis.track.name
    if analysis.track.source.startswith("activity:"):
        name = f"{name} {analysis.track.source.removeprefix('activity:activity-')}"
    root = Path(cfg.cache_dir) / "routes"
    base = slug(name)
    want = store.identity(analysis.track.source)
    for n in range(1, 100):
        out = root / (base if n == 1 else f"{base}-{n}")
        meta = out / store.META
        if not out.exists() or not meta.is_file():
            return out
        try:
            if store.meta_identity(json.loads(meta.read_text())) == want:
                return out
        except (OSError, ValueError):
            return out
    return root / f"{base}-{datetime.now():%Y%m%d%H%M%S}"


def save(analysis: Analysis, out_dir: Path | None = None, *, cfg: Config | None = None,
         plot: bool = True, origin: str = "") -> dict[str, Path]:
    """Write sections.csv, the resampled route with terrain heights (route.gpx), the profile
    plot (profile.png), meta.json and points.parquet to `out_dir`, default
    `<cache_dir>/routes/<name>/`."""
    import gpxpy.gpx

    cfg = cfg or load_config()
    out = Path(out_dir) if out_dir else _default_dir(analysis, cfg)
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
    store.write(analysis, out, report(analysis), origin=origin)
    files["meta"] = out / store.META
    analysis.files = files
    return files


def run(*, gpx: str | Path | None = None, activity: str | None = None, cfg: Config | None = None,
        step_m: float = DEFAULT_STEP_M, surface: bool = True, origin: str = "",
        out_dir: Path | None = None) -> tuple[Analysis, str]:
    """Analyze and save one route; returns the analysis and its folder name under routes/.
    Raises TrackError / ValueError / FileNotFoundError for an unusable input."""
    cfg = cfg or load_config()
    if (gpx is None) == (activity is None):
        raise ValueError("give exactly one of gpx or activity")
    track = from_gpx(gpx) if gpx is not None else from_activity(str(activity), cfg=cfg)
    result = analyze(track, step_m=step_m, surface=surface, cfg=cfg)
    files = save(result, out_dir, cfg=cfg, origin=origin)
    return result, files["sections"].parent.name


def _km(value: float) -> str:
    return f"{value:.1f}"


def _surface_cells(r) -> str:
    tech = "n/a" if pd.isna(r["technicality"]) else f"{r['technicality']:.1f}"
    flag = "  TECHNICAL DESCENT" if r["technical_descent"] else ""
    return f"  {r['main_type']}, {r['surface_coverage']:.0%} known, tech {tech}{flag}"


def _hms(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _pace(min_km: float) -> str:
    whole = int(min_km)
    secs = int(round((min_km - whole) * 60))
    if secs == 60:
        whole, secs = whole + 1, 0
    return f"{whole}:{secs:02d}"


def _effort_cells(r) -> str:
    if not np.isfinite(r.get("moving_s", np.nan)) or r["moving_s"] <= 0:
        return ""
    out = f", {_hms(r['moving_s'])}"
    if np.isfinite(r.get("pace_min_km", np.nan)):
        out += f" {_pace(r['pace_min_km'])}/km"
    if np.isfinite(r.get("vam_m_h", np.nan)):
        out += f" {r['vam_m_h']:.0f} m/h"
    if np.isfinite(r.get("avg_hr", np.nan)):
        out += f" HR {r['avg_hr']:.0f}"
    return out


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
    if "surface" in s:
        sf = s["surface"]
        types = [f"{t} {km / total:.0%}" for t, km in sf["type_km"].items() if km > 0]
        groups = [f"{g} {km / total:.0%}" for g, km in sf["surface_km"].items() if km > 0]
        lines.append("Trail type: " + ", ".join(types))
        lines.append(f"Surface: {', '.join(groups)} (OSM surface known for "
                     f"{sf['surface_coverage']:.0%} of the route)")
        tech = analysis.sections[analysis.sections["technical_descent"].astype(bool)]
        if len(tech):
            parts = [f"km {r['from_km']:.1f}-{r['to_km']:.1f} ({r['avg_grade_pct']:.0f} %, "
                     f"max {r['max_down_pct']:.0f} %, {r['main_type']})" for _, r in tech.iterrows()]
            lines.append("Technical descents: " + "; ".join(parts))
        else:
            lines.append("Technical descents: none flagged")
    if s.get("effort"):
        e = s["effort"]
        lines.append(f"Run: moving {_hms(e['moving_s'])} (elapsed {_hms(e['elapsed_s'])})"
                     + (f" · {_pace(e['pace_min_km'])} /km" if e.get("pace_min_km") else "")
                     + (f" · HR {e['avg_hr']:.0f}" if e.get("avg_hr") else ""))
    if s.get("waypoints"):
        lines.append("Waypoints: " + ", ".join(f"{w['name']} km {w['km']:.1f}" for w in s["waypoints"]))
    for note in analysis.notes:
        lines.append(f"Note: {note}")

    has_surface = "main_type" in analysis.sections
    has_effort = "moving_s" in analysis.sections
    lines += ["", "Sections (km, type, length, D+/D-, avg / max gradient over 100 m"
              + (", main trail type, surface known, technicality 0-5):" if has_surface else "):")]
    for _, r in analysis.sections.iterrows():
        steep = (f"max {r['max_up_pct']:.0f} %" if r["type"] == "climb" else
                 f"max {r['max_down_pct']:.0f} %" if r["type"] == "descent" else
                 f"{r['max_down_pct'] + 0:.0f}/+{r['max_up_pct'] + 0:.0f} %")
        lines.append(f"- {r['from_km']:5.1f}-{r['to_km']:5.1f} {r['type']:<7} "
                     f"{r['length_km']:4.1f} km  +{abs(r['d_plus_m']):.0f}/-{abs(r['d_minus_m']):.0f} m  "
                     f"{r['avg_grade_pct']:+.0f} %  {steep}" + (_surface_cells(r) if has_surface else "")
                     + (_effort_cells(r) if has_effort else ""))
    lines += ["", "Not yet in this version: personal predicted times."]
    if analysis.files:
        lines.append("Files: " + ", ".join(f"{k} {v}" for k, v in analysis.files.items()))
    if analysis.attribution:
        lines.append(analysis.attribution)
    return "\n".join(lines)
