"""The race log as plain text, for the command line and for chat tools."""

from __future__ import annotations

import pandas as pd

from myrun.config import Config
from myrun.dates import today_ts
from myrun.races import match, store

# Fields a result is complete with; `pending` lists the recent races that lack one.
RESULT_FIELDS = ("official_time_s", "rank_all", "total_all", "diploma")
# Road distances compared as personal bests: (label, km, tolerance in km). Chosen.
BEST_DISTANCES = (("5 km", 5.0, 0.3), ("10 km", 10.0, 0.5), ("Half marathon", 21.1, 0.6),
                  ("Marathon", 42.2, 1.0))


def clock(seconds) -> str:
    """2561 -> '42:41', 6834 -> '1:53:54'; 'n/a' when missing."""
    if store.is_empty(seconds):
        return "n/a"
    total = int(round(float(seconds)))
    hours, rest = divmod(total, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"


def pace(seconds, km) -> str:
    if store.is_empty(seconds) or store.is_empty(km) or not km:
        return "n/a"
    per_km = int(round(float(seconds) / float(km)))
    return f"{per_km // 60}:{per_km % 60:02d}/km"


def link(cfg: Config, race_id: int | None = None) -> str:
    if not cfg.dashboard_url:
        return ""
    return f"{cfg.dashboard_url}/Races" + (f"?race={int(race_id)}" if race_id is not None else "")


def _rank(rank, total, pct) -> str:
    if store.is_empty(rank):
        return ""
    text = f"{int(rank)}"
    if not store.is_empty(total):
        text += f"/{int(total)} ({pct:.1f} %)"
    return text


def line(race) -> str:
    """One race on one line."""
    parts = [f"[{int(race['id'])}] {pd.Timestamp(race['date']):%Y-%m-%d} {str(race['name']).strip()}"]
    detail = []
    if not store.is_empty(race.get("type")):
        detail.append(str(race["type"]))
    if not store.is_empty(race.get("distance_km")):
        detail.append(f"{race['distance_km']:g} km")
    if not store.is_empty(race.get("elevation_m")) and race["elevation_m"]:
        detail.append(f"{race['elevation_m']:.0f} m+")
    if detail:
        parts.append("(" + ", ".join(detail) + ")")
    if race["status"] != "done":
        parts.append(f"[{race['status']}]")
    time_s = race.get("official_time_s")
    if not store.is_empty(time_s):
        parts.append(f"{clock(time_s)} official, {pace(time_s, race.get('distance_km'))}")
    elif not store.is_empty(race.get("watch_time_s")):
        parts.append(f"{clock(race['watch_time_s'])} watch (no official time)")
    rank = _rank(race.get("rank_all"), race.get("total_all"), race.get("rank_pct"))
    if rank:
        parts.append(f"rank {rank}")
    if not store.is_empty(race.get("diploma")):
        parts.append("diploma")
    return " ".join(parts)


def filtered(cfg: Config, *, year: int | None = None, kind: str = "", query: str = "",
             status: str = "") -> pd.DataFrame:
    races = store.table(cfg)
    if year:
        races = races[races["date"].dt.year == int(year)]
    if kind:
        races = races[races["type"] == kind.lower()]
    if status:
        races = races[races["status"] == status.lower()]
    if query:
        words = store._fold(query).split()
        text = (races["name"].fillna("") + " " + races["place"].fillna("")).map(store._fold)
        races = races[text.map(lambda t: all(w in t for w in words))]
    return races.sort_values(["date", "id"], ascending=False)


def list_text(cfg: Config, *, year: int | None = None, kind: str = "", query: str = "",
              status: str = "", limit: int = 100) -> str:
    races = filtered(cfg, year=year, kind=kind, query=query, status=status)
    if races.empty:
        return "No races match." if (year or kind or query or status) else "The race log is empty."
    planned = races[races["status"] == "planned"].sort_values("date")
    run = races[races["status"] != "planned"]
    lines = [f"{len(run)} race(s) run" + (f", {len(planned)} planned" if len(planned) else "")
             + ". Times are official unless marked; [id] is what the other race-log tools take."]
    if len(planned):
        lines.append("\nPlanned:")
        today = today_ts()
        for race in planned.to_dict("records"):
            days = (race["date"] - today).days
            when = "today" if days == 0 else f"in {days} d" if days > 0 else f"{-days} d ago, no run found"
            lines.append(f"  {line(race)} · {when}")
    if len(run):
        lines.append("\nRun, newest first:")
        lines += [f"  {line(race)}" for race in run.head(limit).to_dict("records")]
        if len(run) > limit:
            lines.append(f"  … {len(run) - limit} older race(s) not shown: narrow by year, type or name.")
    if link(cfg):
        lines.append(f"\n{link(cfg)}")
    return "\n".join(lines)


def show_text(cfg: Config, ref: str) -> str:
    race = store.find(cfg, ref)
    full = store.table(cfg)
    row = full[full["id"] == race["id"]].iloc[0].to_dict()
    sources = race["sources"]
    lines = [line(row), ""]
    for field, (kind, label) in store.FIELDS.items():
        value = race.get(field)
        if field in ("name", "date") or store.is_empty(value):
            continue
        if kind == "duration":
            shown = clock(value)
        elif kind == "int":
            shown = f"{int(value)}"
        elif kind == "number":
            shown = f"{value:g}"
        else:
            shown = str(value)
        origin = sources.get(field)
        note = f"  (from {origin})" if origin and origin != "manual" else ""
        lines.append(f"{label}: {shown}{note}")
    for pct, rank, total in store.PERCENTAGES:
        if not store.is_empty(row.get(pct)):
            lines.append(f"{store.PCT_LABELS[pct]}: {row[pct]:.2f} %")
    official, watch = race.get("official_time_s"), race.get("watch_time_s")
    if not store.is_empty(official) and not store.is_empty(race.get("distance_km")):
        lines.append(f"Pace (official time, official distance): {pace(official, race['distance_km'])}")
    if not store.is_empty(official) and not store.is_empty(watch):
        lines.append(f"Watch minus official: {watch - official:+.0f} s")
    from myrun.races import planner        # here: planner formats with this module
    lines += [f"Goal {goal}: {text}" for goal, text in planner.goals_text(store.plan(cfg, race["id"]))]
    missing = [store.FIELDS[f][1].lower() for f in RESULT_FIELDS if store.is_empty(race.get(f))]
    if missing and race["status"] == "done":
        lines.append(f"Still missing: {', '.join(missing)}")
    if link(cfg):
        lines.append(f"\n{link(cfg, race['id'])}")
    return "\n".join(lines)


def changed_text(changed: dict) -> str:
    """'official time 42:41, rank 840' for a dict of changed fields."""
    parts = []
    for field, value in changed.items():
        kind, label = store.FIELDS[field]
        if store.is_empty(value):
            shown = "cleared"
        elif kind == "duration":
            shown = clock(value)
        elif kind == "int":
            shown = f"{int(value)}"
        elif kind == "number":
            shown = f"{value:g}"
        elif kind == "url":
            shown = "link"
        else:
            shown = str(value)
        parts.append(f"{label.lower()} {shown}")
    return ", ".join(parts)


def bests_text(cfg: Config) -> str:
    """Best official time per standard road distance, all-time and in the last 12 months."""
    races = store.table(cfg)
    road = races[(races["status"] == "done") & (races["type"] == "road")
                 & races["official_time_s"].notna()]
    since = today_ts() - pd.DateOffset(years=1)
    lines = ["Best official times on the road (race log):"]
    for label, km, tolerance in BEST_DISTANCES:
        near = road[(road["distance_km"] - km).abs() <= tolerance]
        if near.empty:
            continue
        best = near.loc[near["official_time_s"].idxmin()]
        text = (f"{label}: {clock(best['official_time_s'])} ({best['name'].strip()}, "
                f"{best['date']:%Y-%m-%d}), {len(near)} race(s)")
        recent = near[near["date"] >= since]
        if len(recent) and recent["official_time_s"].idxmin() != best.name:
            latest = recent.loc[recent["official_time_s"].idxmin()]
            text += (f"; best of the last 12 months {clock(latest['official_time_s'])} "
                     f"({latest['name'].strip()}, {latest['date']:%Y-%m-%d})")
        lines.append(text)
    return "\n".join(lines) if len(lines) > 1 else "No road races with an official time yet."


def pending(cfg: Config, days: int = 30, only: int | None = None) -> list[dict]:
    """Races run in the last `days` days whose result is incomplete: what a job that looks
    for results (in mail, on a results site) should work on. With `only` (a race id), that
    race alone, however long ago it was."""
    races = store.table(cfg)
    today = today_ts()
    recent = races[(races["status"] == "done") & (races["date"] <= today)]
    if only is not None:
        recent = recent[recent["id"] == only]
    else:
        recent = recent[recent["date"] >= today - pd.Timedelta(days=days)]
    out = []
    for race in recent.to_dict("records"):
        missing = [f for f in RESULT_FIELDS if store.is_empty(race.get(f))]
        if missing:
            out.append({"id": int(race["id"]), "name": str(race["name"]).strip(),
                        "date": f"{race['date']:%Y-%m-%d}",
                        "place": None if store.is_empty(race.get("place")) else race["place"],
                        "distance_km": None if store.is_empty(race["distance_km"]) else race["distance_km"],
                        "watch_time_s": None if store.is_empty(race["watch_time_s"]) else race["watch_time_s"],
                        "start_time": None if store.is_empty(race.get("start_time")) else race["start_time"],
                        "official_time_s": None if store.is_empty(race["official_time_s"])
                        else race["official_time_s"],
                        "missing": missing})
    return out


def sync(cfg: Config) -> dict:
    """The daily upkeep: planned races from the plan, watch values for races that were
    run, and what is still open. Plain data, for a job; `sync_text` for a person."""
    planned = match.plan_races(cfg)
    filled = match.fill_all(cfg)
    late = match.overdue(cfg)
    return {
        "planned": [{"id": r["id"], "name": r["name"], "date": r["date"]} for r in planned],
        "filled": [{"id": race["id"], "name": race["name"], "date": race["date"],
                    "fields": sorted(changed), "text": changed_text(changed)}
                   for race, changed in filled],
        "overdue": [{"id": int(r.id), "name": r.name, "date": f"{r.date:%Y-%m-%d}"}
                    for r in late.itertuples()],
        "pending": pending(cfg),
    }


def sync_text(result: dict) -> str:
    lines = []
    for race in result["planned"]:
        lines.append(f"Planned from the plan: [{race['id']}] {race['date']} {race['name']}")
    for race in result["filled"]:
        lines.append(f"Filled from the watch: [{race['id']}] {race['date']} {race['name']}: {race['text']}")
    for race in result["overdue"]:
        lines.append(f"Planned but no run found: [{race['id']}] {race['date']} {race['name']} "
                     "(set the status or the date, or delete it)")
    for race in result["pending"]:
        names = ", ".join(store.FIELDS[f][1].lower() for f in race["missing"])
        lines.append(f"Result incomplete: [{race['id']}] {race['date']} {race['name']}: {names}")
    return "\n".join(lines) if lines else "The race log is up to date."
