"""Plain-text answers about saved route analyses, for chat (the MCP tools) and the terminal.

list   every saved analysis, one line each
show   one analysis: its report, what your runs and notes say about its terrain, the runs
       and races most like it with a time range, and a race plan when marks or a target
       time are given (or the GPX has waypoints)
notes  your trail notes (all, or those on one route); note_add / note_delete change them
races  every race in the race log next to its analysis: km, D+, technical km, official time
       and pace per km-effort; analyzes the races that have none yet, a few per call
"""

from __future__ import annotations

import time
from contextlib import closing
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from myrun.config import RUN_SPORTS, Config
from myrun.optional import read_races
from myrun.routes import conditions, plan, similar, store, terrain, trailnotes

def link(folder: str | None, cfg: Config) -> str:
    """The dashboard's Analysis page (one analysis when `folder` is given); links.dashboard_url
    in the config, else just the page name."""
    base = f"{cfg.dashboard_url}/Analysis" if cfg.dashboard_url else "the dashboard's Analysis page"
    if not folder:
        return base
    return f"{base}?{urlencode({'a': folder})}" if cfg.dashboard_url else f"{base} (id {folder})"


def _num(v, pattern: str) -> str:
    return pattern.format(v) if pd.notna(v) else "-"


# ---- list ----------------------------------------------------------------------------------

def list_text(cfg: Config, query: str = "", limit: int = 50) -> str:
    df = store.list_all(cfg)
    if query:
        q = query.lower()
        df = df[df["name"].str.lower().str.contains(q, regex=False)
                | df["folder"].str.contains(q, regex=False)]
    if df.empty:
        return "No saved route analyses" + (f" matching {query!r}." if query else ".")
    lines = [f"{len(df)} saved route analyses" + (f" matching {query!r}" if query else "")
             + " (newest first). Ask for one by its id with route_show."]
    for r in df.head(limit).itertuples():
        src = f"activity {r.activity_id}" if pd.notna(r.activity_id) and r.activity_id else "GPX"
        lines.append(f"- {r.name} [id {r.folder}]: {_num(r.distance_km, '{:.1f}')} km, "
                     f"D+ {_num(r.d_plus_m, '{:.0f}')} m, technical {_num(r.technical_km, '{:.1f}')} km, "
                     f"{src}, analyzed {str(r.created)[:10]}")
    if len(df) > limit:
        lines.append(f"... and {len(df) - limit} more (narrow with a query).")
    return "\n".join(lines)


# ---- show ----------------------------------------------------------------------------------

def resolve(ref: str, cfg: Config) -> str:
    """A folder name from a folder name, an activity id, or a unique part of a route name."""
    ref = (ref or "").strip()
    if not ref:
        raise ValueError("say which analysis: its id, an activity id or part of its name")
    df = store.list_all(cfg)
    if ref in set(df["folder"]):
        return ref
    ident = ref.removeprefix("activity-")
    if ident.isdigit():
        hit = store.find_activity(ident, cfg)
        if hit:
            return hit
        raise ValueError(f"activity {ident} has no analysis yet (route_analyze makes one)")
    hits = df[df["name"].str.lower().str.contains(ref.lower(), regex=False)
              | df["folder"].str.contains(ref.lower(), regex=False)]
    if len(hits) == 1:
        return hits.iloc[0]["folder"]
    if hits.empty:
        raise ValueError(f"no saved analysis matches {ref!r} (route_list shows them)")
    options = ", ".join(f"{r.name} [{r.folder}]" for r in hits.head(8).itertuples())
    raise ValueError(f"{len(hits)} analyses match {ref!r}: {options}. Give the id.")


def _activities(cfg: Config) -> pd.DataFrame:
    from myrun.activities import activities
    try:
        return activities(cfg=cfg)
    except Exception:          # no Strava DB: the comparison is simply left out
        return pd.DataFrame()


def similar_text(meta: dict, cfg: Config, acts: pd.DataFrame | None = None) -> tuple[list[str], tuple | None]:
    s = meta.get("summary") or {}
    km, dplus = s.get("distance_km"), s.get("d_plus_m")
    if not km or dplus is None:
        return [], None
    acts = _activities(cfg) if acts is None else acts
    races, _ = read_races(cfg)
    run_day = None
    if meta.get("activity_id") and not acts.empty:
        hit = acts[acts["activity_id"].astype(str).str.removeprefix("activity-") == str(meta["activity_id"])]
        run_day = hit["start"].iloc[0] if len(hit) else None
    like_races = similar.races_like(races, km, dplus, skip_day=run_day)
    like_runs = similar.runs_like(acts, km, dplus, exclude_id=meta.get("activity_id")) \
        if not acts.empty else pd.DataFrame()
    by_race, by_run = similar.estimate(like_races, km, dplus), similar.estimate(like_runs, km, dplus)
    lines = ["", "Most like this route (estimate from your history, not a prediction: pace per "
             "km-effort = km + D+/100 of the closest, 25th-75th percentile):"]
    if by_race:
        lines.append(f"At race effort: {plan.clock(by_race[0])}-{plan.clock(by_race[2])}")
    if by_run:
        lines.append(f"At training effort: {plan.clock(by_run[0])}-{plan.clock(by_run[2])}")
    for title, df in (("Races (official time)", like_races), ("Trail runs (moving time)", like_runs)):
        if df is None or df.empty:
            continue
        lines.append(f"{title}:")
        for r in df.itertuples():
            lines.append(f"- {pd.Timestamp(r.date):%Y-%m-%d} {str(r.name)[:40].strip()}: {r.km:.1f} km, "
                         f"D+ {r.dplus:.0f} m, {plan.clock(r.seconds)}, "
                         f"{_pace(r.s_per_km_effort / 60)}/km-effort")
    if len(lines) == 2:
        return [], None
    return lines, by_race or by_run


def _pace(min_km: float) -> str:
    m, sec = int(min_km), int(round((min_km - int(min_km)) * 60))
    m, sec = (m + 1, 0) if sec == 60 else (m, sec)
    return f"{m}:{sec:02d}"


def trail_knowledge(points: pd.DataFrame | None, sections: pd.DataFrame, cfg: Config) -> dict:
    """What your runs and notes know of this route: per-point factors, per-section
    slower_pct/known, slow stretches, coverage, and the notes it passes (with km)."""
    empty = {"factors": None, "sections": None, "stretches": [], "coverage": 0.0, "notes": []}
    if points is None or not len(points):
        return empty
    factors = terrain.point_factors(points, terrain.load_learned(cfg))
    try:
        notes = trailnotes.on_route(points, trailnotes.load_all(cfg))
    except ValueError:
        notes = []
    return {"factors": factors,
            "sections": terrain.section_terrain(points, sections, factors) if len(sections) else None,
            "stretches": terrain.slow_stretches(points, factors),
            "coverage": terrain.coverage(factors), "notes": notes}


def knowledge_text(k: dict, cfg: Config) -> list[str]:
    lines = ["", "What you know of this trail:"]
    learned = terrain.load_learned(cfg)
    if learned is None:
        lines.append("- Not learned yet from your runs (python -m myrun.routes learn).")
    elif k["coverage"] == 0:
        lines.append("- None of it is where your past runs went (or too few runs there).")
    else:
        lines.append(f"- Your past runs cover {k['coverage']:.0%} of it (places with at least "
                     f"{terrain.MIN_RUNS} runs).")
        if k["stretches"]:
            lines.append("- Where you were slower than the gradient explains (roots, rocks, sand, "
                         "overgrowth, crowds...: the runs do not say which):")
            for s in k["stretches"][:8]:
                lines.append(f"  km {s['from_km']:.1f}-{s['to_km']:.1f}: {s['slower_pct']:+.0f} % "
                             f"({s['runs']} runs)")
        else:
            lines.append("- No stretch where you were clearly slower than the gradient explains.")
    for hit in k["notes"]:
        lines.append(f"- Your note, km {hit['from_km']:.1f}-{hit['to_km']:.1f}: "
                     + trailnotes.describe(hit["note"]))
    return lines


def _activity_start(meta: dict, acts: pd.DataFrame):
    if not meta.get("activity_id") or acts is None or acts.empty:
        return None
    hit = acts[acts["activity_id"].astype(str).str.removeprefix("activity-") == str(meta["activity_id"])]
    return pd.Timestamp(hit["start"].iloc[0]).to_pydatetime() if len(hit) else None


def _deg(v, unit="°C") -> str:
    return "?" if v is None or pd.isna(v) else f"{v:.0f}{unit}"


def conditions_for(stored, cfg: Config, start, target_s, factors=None):
    """(per-point conditions, info) at `start` with arrivals from the plan model over
    `target_s`; for a recorded run without a start: its own start and times."""
    from myrun.routes import dem
    pts = stored.points
    if start is None or not target_s:
        return None, None
    arr = plan.arrival_s(pts, target_s, factors)
    try:
        src = dem.get_source("copernicus", cfg.cache_dir)
        heights = src.heights if src else None
    except ValueError:
        heights = None
    return conditions.conditions(pts, arr, start, cache_dir=cfg.cache_dir, heights=heights)


def conditions_text(cond, info, how: str) -> list[str]:
    s = conditions.summary(cond)
    when = pd.Timestamp(info["start"])
    lines = ["", f"Sun, shade and weather ({how}: start {when:%a %d %b %Y %H:%M}, "
                 f"finish about {s['finish']['time']}"
             + (f"; weather: {info['weather_source']}" if info.get("weather_source") else "") + "):"]
    land = ", ".join(f"{k} {v:.0f} %" for k, v in sorted(s["land"].items(), key=lambda kv: -kv[1]))
    if s["trees_pct"] is not None:
        lines.append(f"- Under trees {s['trees_pct']:.0f} % of the route; in direct sun "
                     f"{s['sun_pct']:.0f} % of the daylight part with a clear sky (terrain shadow "
                     f"and trees counted)" + (f"; land: {land}" if land else ""))
    if s["dark_pct"] >= 1:
        lines.append(f"- In the dark: {s['dark_pct']:.0f} % of the route (sun below the horizon).")
    for end in ("start", "finish"):
        w = s[end]
        if w["temp_c"] is not None:
            lines.append(f"- {end.capitalize()} {w['time']}: {_deg(w['temp_c'])} (feels "
                         f"{_deg(w['feels_c'])}), wind {_deg(w['wind_kmh'], ' km/h')}, cloud "
                         f"{_deg(w['cloud_pct'], ' %')}"
                         + (f", rain chance {_deg(w['rain_pct'], ' %')}" if w["rain_pct"] is not None else ""))
    for n in info["notes"]:
        lines.append(f"- Note: {n}")
    lines.append(f"- {conditions.WORLDCOVER_ATTRIBUTION}; {conditions.WEATHER_ATTRIBUTION}")
    return lines


def plan_text(stored, marks: str, target: str, estimate, factors=None, start=None,
              cfg: Config | None = None) -> list[str]:
    s = stored.meta.get("summary") or {}
    if stored.points is None or not len(stored.points):
        return []
    km = s.get("distance_km") or 0
    mark_list = plan.parse_marks(marks, km) if marks else (s.get("waypoints") or [])
    target_s = plan.parse_duration(target) if target else None
    if target and target_s is None:
        return ["", f"Race plan: could not read the target time {target!r} (write h:mm)."]
    if not mark_list and target_s is None and start is None:
        return []
    if target_s is None:
        effort = s.get("effort") or {}
        target_s = effort.get("moving_s") or (estimate[1] if estimate else None)
    use = factors if factors is not None and np.isfinite(factors).any() else None
    legs = plan.legs(stored.points, mark_list, target_s, use)
    how = "km-effort and the terrain your runs know" if use is not None else "km-effort"
    cond_lines, legc = [], None
    if start is not None and not target_s:
        cond_lines = ["", "Sun, shade and weather: give a target time as well (no estimate "
                          "for this route)."]
    if start is not None and target_s and cfg is not None:
        cond, info = conditions_for(stored, cfg, start, target_s, use)
        cond_lines = conditions_text(cond, info, "planned")
        legc = conditions.leg_conditions(stored.points, cond, legs)
    lines = ["", "Race plan" + (f" for {plan.clock(target_s)} (time shared by {how})"
                                if target_s else "") + ":"]
    for _, r in legs.iterrows():
        times = f", leg {r['leg_time']}, arrive {r['at_time']}" if "leg_time" in legs else ""
        trail = f", {r['trail']}" if "trail" in legs and r["trail"] else ""
        if "terrain_pct" in legs and abs(r["terrain_pct"]) >= 3:
            trail += f", terrain {r['terrain_pct']:+.0f} %"
        if legc is not None:
            c = legc.loc[_]
            trail += f", sun {c['sun_pct']:.0f} %"
            if pd.notna(c["temp_min"]):
                trail += (f", {c['temp_min']:.0f}-{c['temp_max']:.0f} °C (feels up to "
                          f"{c['feels_max']:.0f}), wind up to {c['wind_max']:.0f} km/h")
            if c["flag"]:
                trail += f", {c['flag'].upper()}"
        lines.append(f"- {r['from']} -> {r['to']} (km {r['at_km']:.1f}): {r['km']:.1f} km, "
                     f"+{r['d_plus_m']:.0f}/-{r['d_minus_m']:.0f} m{trail}{times}")
    return cond_lines + lines


def show_text(cfg: Config, ref: str, marks: str = "", target: str = "", start: str = "") -> str:
    folder = resolve(ref, cfg)
    stored = store.load(folder, cfg)
    meta = stored.meta
    text = [meta.get("report") or f"{stored.name}: analyzed before reports were kept; analyze it again."]
    k = trail_knowledge(stored.points, stored.sections, cfg)
    text += knowledge_text(k, cfg)
    sim, estimate = similar_text(meta, cfg)
    text += sim
    factors = k["factors"]["factor"].to_numpy() if k["factors"] is not None else None
    when = conditions.parse_start(start) if start else None
    text += plan_text(stored, marks, target, estimate, factors, when, cfg)
    timed = stored.points is not None and "time_s" in stored.points \
        and stored.points["time_s"].notna().all()
    began = _activity_start(meta, _activities(cfg)) if when is None and timed else None
    if began is not None:                # a recorded run: the conditions it had
        from myrun.routes import dem
        arr = (stored.points["time_s"] - stored.points["time_s"].iat[0]).to_numpy()
        src = dem.get_source("copernicus", cfg.cache_dir)
        cond, info = conditions.conditions(stored.points, arr, began, cache_dir=cfg.cache_dir,
                                           heights=src.heights if src else None)
        text += conditions_text(cond, info, "as run")
    elif when is None and stored.points is not None:
        text += ["", "Sun, shade and weather: give a start (date and time) for the sun, shade "
                     "and weather along the route."]
    text += ["", f"On the dashboard (map, interactive profile): {link(folder, cfg)}"]
    return "\n".join(text)


# ---- races ---------------------------------------------------------------------------------

def race_activity(conn, day: pd.Timestamp) -> str | None:
    """The longest run with GPS recorded on a race day: the race itself, as a rule."""
    marks = ",".join("?" * len(RUN_SPORTS))
    row = conn.execute(
        "SELECT a.activityId FROM Activity a JOIN ActivityStream s ON s.activityId = a.activityId "
        f"AND s.streamType = 'latlng' WHERE substr(a.startDateTime, 1, 10) = ? AND a.sportType IN ({marks}) "
        "ORDER BY a.distance DESC LIMIT 1", (f"{day:%Y-%m-%d}", *RUN_SPORTS)).fetchone()
    return str(row[0]).removeprefix("activity-") if row else None


def races_table(cfg: Config, *, analyze_max: int = 0, budget_s: float = 90.0,
                kind: str = "") -> tuple[pd.DataFrame, dict]:
    """One row per race of the race log, newest first, with its analysis (if any). Analyzes up
    to `analyze_max` races that have a GPS run but no analysis, starting none after `budget_s`."""
    from myrun.routes.analyze import run
    from myrun.stravadb import open_db

    races, state = read_races(cfg)
    if races is None:
        raise ValueError(f"race log not available: {state.message or state.status}")
    races = races.drop_duplicates(subset=["date", "distance_km"]).sort_values("date", ascending=False)
    if kind and "type" in races:
        races = races[races["type"] == kind.lower()]
    saved = store.list_all(cfg)
    by_activity = {str(a): f for a, f in zip(saved["activity_id"], saved["folder"])
                   if pd.notna(a) and a}
    start, made, failed = time.monotonic(), 0, []
    rows = []
    with closing(open_db(cfg)) as conn:
        for race in races.itertuples():
            aid = race_activity(conn, race.date)
            folder = by_activity.get(aid) if aid else None
            if aid and not folder and made < analyze_max and time.monotonic() - start < budget_s:
                try:
                    _, folder = run(activity=aid, cfg=cfg, origin="races")
                    made += 1
                    by_activity[aid] = folder
                except Exception as exc:          # one bad track never stops the table
                    failed.append(f"{race.name}: {exc}")
            rows.append({"date": race.date, "race": str(race.name).strip(),
                         "type": getattr(race, "type", ""), "official_km": race.distance_km,
                         "official_dplus": getattr(race, "elevation_m", None),
                         "official_s": getattr(race, "official_time_s", None),
                         "rank_pct": getattr(race, "rank_pct", None),
                         "activity_id": aid, "folder": folder})
    table = pd.DataFrame(rows)
    if not table.empty:
        info = {f: store.load(f, cfg).meta.get("summary") or {} for f in table["folder"].dropna()}
        table["km"] = table["folder"].map(lambda f: info.get(f, {}).get("distance_km"))
        table["dplus"] = table["folder"].map(lambda f: info.get(f, {}).get("d_plus_m"))
        table["technical_km"] = table["folder"].map(
            lambda f: ((info.get(f, {}).get("surface") or {}).get("type_km") or {}).get("technical singletrack"))
        km = table["km"].fillna(table["official_km"])
        dplus = table["dplus"].fillna(pd.to_numeric(table["official_dplus"], errors="coerce")).fillna(0)
        table["s_per_km_effort"] = pd.to_numeric(table["official_s"], errors="coerce") / (km + dplus / 100)
    stats = {"made": made, "failed": failed,
             "waiting": int((table["activity_id"].notna() & table["folder"].isna()).sum()) if len(table) else 0,
             "no_gps": int(table["activity_id"].isna().sum()) if len(table) else 0}
    return table, stats


def races_text(cfg: Config, *, analyze_max: int = 3, budget_s: float = 90.0, kind: str = "") -> str:
    table, st = races_table(cfg, analyze_max=analyze_max, budget_s=budget_s, kind=kind)
    if table.empty:
        return "The race log has no races" + (f" of type {kind}." if kind else ".")
    lines = [f"{len(table)} races in the race log" + (f" ({kind})" if kind else "")
             + ", newest first. km and D+ from the analysis (terrain heights) where there is one, "
             "else the official figures (marked *). Pace per km-effort = official time / "
             "(km + D+/100): lower is a stronger race, comparable across routes."]
    for r in table.itertuples():
        analysed = pd.notna(r.folder)
        km = r.km if analysed else r.official_km
        dp = r.dplus if analysed else r.official_dplus
        star = "" if analysed else "*"
        parts = [f"{pd.Timestamp(r.date):%Y-%m-%d} {r.race}" + (f" ({r.type})" if r.type else ""),
                 f"{_num(km, '{:.1f}')} km{star}", f"D+ {_num(dp, '{:.0f}')} m{star}"]
        if analysed and pd.notna(r.technical_km):
            parts.append(f"technical {r.technical_km:.1f} km")
        if pd.notna(r.official_s):
            parts.append(f"time {plan.clock(r.official_s)}")
        if pd.notna(r.s_per_km_effort):
            parts.append(f"{_pace(r.s_per_km_effort / 60)}/km-effort")
        if pd.notna(r.rank_pct):
            parts.append(f"top {r.rank_pct:.0f} %")
        parts.append(f"[id {r.folder}]" if analysed else
                     "(no analysis yet)" if pd.notna(r.activity_id) else "(no GPS run that day)")
        lines.append("- " + ", ".join(parts))
    if st["made"]:
        lines.append(f"\nAnalyzed {st['made']} race(s) now.")
    if st["waiting"]:
        lines.append(f"{st['waiting']} race(s) with a GPS run still have no analysis: call "
                     "route_races again to analyze the next few.")
    for f in st["failed"]:
        lines.append(f"Could not analyze {f}")
    lines.append(f"\nAll analyses: {link(None, cfg)}")
    return "\n".join(lines)


# ---- trail notes ---------------------------------------------------------------------------

def notes_text(cfg: Config, ref: str = "") -> str:
    if ref:
        folder = resolve(ref, cfg)
        stored = store.load(folder, cfg)
        hits = trailnotes.on_route(stored.points, trailnotes.load_all(cfg))
        if not hits:
            return f"No trail notes on {stored.name} yet (route_note_add writes one)."
        return "\n".join([f"Trail notes on {stored.name}:"] + [
            f"- km {h['from_km']:.1f}-{h['to_km']:.1f}: {trailnotes.describe(h['note'])}" for h in hits])
    notes = trailnotes.load_all(cfg)
    if not notes:
        return "No trail notes yet (route_note_add writes one)."
    return "\n".join([f"{len(notes)} trail notes (newest first):"] + [
        f"- {trailnotes.describe(n)}" for n in sorted(notes, key=lambda n: n.get("created", ""),
                                                       reverse=True)])


def note_add_text(cfg: Config, ref: str, from_km: float, to_km: float, text: str) -> str:
    folder = resolve(ref, cfg)
    note = trailnotes.add(cfg, folder, from_km, to_km, text)
    tags = f" Tags: {', '.join(note['tags'])}." if note["tags"] else ""
    return (f"Saved note {note['id']} on {note['route']} km {note['from_km']:g}-{note['to_km']:g}: "
            f"{note['text']}.{tags} It shows on every analysis whose route passes there.")


def note_delete_text(cfg: Config, note_id: str) -> str:
    note = trailnotes.delete(cfg, note_id.strip())
    return f"Deleted note {note['id']}: {note['text']}"


def learn_text(cfg: Config, *, limit: int = 0, budget_s: float = 0.0, retry: bool = False,
               progress=None) -> str:
    r = terrain.collect(cfg, limit=limit, budget_s=budget_s, retry=retry, progress=progress)
    learned = terrain.load_learned(cfg)
    places = int((learned["runs"] >= terrain.MIN_RUNS).sum()) if learned is not None else 0
    return (f"Learned from {r['added']} new run(s) ({r['failed']} failed); {r['seen']} runs seen, "
            f"{r['waiting']} waiting. {places} places known from at least {terrain.MIN_RUNS} runs.")
