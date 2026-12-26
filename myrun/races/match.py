"""What your watch already knows about a race: the recorded time, distance and climb, and
the links to the activity. Also: races ahead in the plan become planned races in the log.

A race is matched to the run or walk recorded on its date whose distance is closest to the
race's, within 20 % (the same rule that marks an activity as a race), a run before a walk;
without a distance in the log it is the longest one that day. Filling never replaces a value that is there.
"""

from __future__ import annotations

from contextlib import closing

import pandas as pd

from myrun import fmt, links
from myrun.config import RUN_SPORTS, Config, load_config
from myrun.dates import today_ts
from myrun.optional import (RACE_MATCH_TOLERANCE, SURFACES, read_garmin_activities, read_plan)
from myrun.races import store
from myrun.stravadb import open_db

FOOT_SPORTS = ("Run", "TrailRun", "Walk", "Hike")     # a race may be a walked march
WATCH_FIELDS = ("activity_id", "watch_time_s", "watch_distance_km", "watch_elevation_m",
                "strava_url", "garmin_url")

# The watch's own total time (start to stop) is `elapsed_time` in Strava's activity JSON;
# moving time leaves out the seconds you stood still, which an official time does not.
_SQL = """
SELECT activityId AS activity_id, startDateTime AS start, sportType AS sport,
       distance / 1000.0 AS distance_km, elevation AS elevation_m,
       COALESCE(CASE WHEN json_valid(data) THEN json_extract(data, '$.elapsed_time') END,
                movingTimeInSeconds) AS elapsed_s
FROM Activity
WHERE COALESCE(markedForDeletion, 0) != 1 AND date(startDateTime) = ?
  AND sportType IN ({sports})
ORDER BY startDateTime
"""


def day_activities(cfg: Config, day) -> pd.DataFrame:
    """The runs and walks recorded on one date."""
    with closing(open_db(cfg)) as conn:
        df = pd.read_sql_query(_SQL.format(sports=", ".join("?" * len(FOOT_SPORTS))), conn,
                               params=[f"{pd.Timestamp(day):%Y-%m-%d}", *FOOT_SPORTS])
    df["start"] = pd.to_datetime(df["start"])
    return df


def pick(activities: pd.DataFrame, distance_km) -> pd.Series | None:
    """The activity that is the race, or None when none fits. Runs are looked at first: a
    walk counts only when no run fits (the walk home after a 5 km race is 5 km too)."""
    runs = activities[activities["sport"].isin(RUN_SPORTS)]
    for pool in (runs, activities.drop(runs.index)):
        if pool.empty:
            continue
        if store.is_empty(distance_km) or not distance_km:
            return pool.loc[pool["distance_km"].idxmax()]
        gap = (pool["distance_km"] - float(distance_km)).abs()
        best = gap.idxmin()
        if gap[best] <= RACE_MATCH_TOLERANCE * float(distance_km):
            return pool.loc[best]
    return None


def _garmin_url(cfg: Config, start: pd.Timestamp) -> str | None:
    garmin, _ = read_garmin_activities(cfg)
    if garmin is None or "garmin_activity_id" not in garmin:
        return None
    gap = (garmin["start"] - start).abs()
    nearest = gap.idxmin()
    if gap[nearest] > pd.Timedelta(seconds=cfg.garmin_join_tolerance_s):
        return None
    return links.garmin_url(garmin.loc[nearest, "garmin_activity_id"])


def watch_values(cfg: Config, race: dict) -> dict:
    """The watch's values for a race, {} when no recorded activity fits."""
    activity = pick(day_activities(cfg, race["date"]), race.get("distance_km"))
    if activity is None:
        return {}
    values = {
        "activity_id": str(activity["activity_id"]),
        "watch_time_s": activity["elapsed_s"],
        "watch_distance_km": round(float(activity["distance_km"]), 2),
        "watch_elevation_m": activity["elevation_m"],
        "strava_url": links.strava_url(activity["activity_id"]),
        "garmin_url": _garmin_url(cfg, activity["start"]),
    }
    return {k: v for k, v in values.items() if not store.is_empty(v)}


def fill(cfg: Config, race_id: int) -> dict:
    """Fill the empty watch fields of one race, and mark a planned race as done once its
    activity is there. Returns {field: value} for what was filled."""
    race = store.get(cfg, race_id)
    if pd.Timestamp(race["date"]) > today_ts():
        return {}
    values = watch_values(cfg, race)
    if not values:
        return {}
    changed = store.update(cfg, race_id, values, source="watch", only_empty=True)
    if race["status"] == "planned":
        changed.update(store.update(cfg, race_id, {"status": "done"}, source="watch"))
    return changed


def fill_all(cfg: Config | None = None) -> list[tuple[dict, dict]]:
    """fill() for every race up to today that still lacks a watch field.
    Returns [(race, filled)] for the races that changed."""
    cfg = cfg or load_config()
    races = store.table(cfg)
    due = races[(races["date"] <= today_ts()) & races["status"].isin(["planned", "done", "dnf"])]
    out = []
    for race in due.to_dict("records"):
        if race["status"] != "planned" and not any(store.is_empty(race[f]) for f in WATCH_FIELDS):
            continue
        filled = fill(cfg, int(race["id"]))
        if filled:
            out.append((store.get(cfg, int(race["id"])), filled))
    return out


def plan_races(cfg: Config | None = None) -> list[dict]:
    """Add the races ahead in the plan that the log does not have on that date, as planned
    races. Returns the races added."""
    cfg = cfg or load_config()
    plan, _ = read_plan(cfg)
    if plan is None:
        return []
    ahead = plan[(plan["type"] == "race") & (plan["date"] >= today_ts())]
    logged = set(store.table(cfg)["date"].dropna())
    added = []
    for row in ahead.drop_duplicates("date").itertuples(index=False):
        if row.date in logged:
            continue
        values = {"name": fmt.race_name(row.session), "date": row.date, "status": "planned",
                  "distance_km": row.distance_km, "elevation_m": getattr(row, "elevation_m", None),
                  "type": row.surface if getattr(row, "surface", None) in SURFACES else None}
        added.append(store.get(cfg, store.add(cfg, values, source="plan")))
    return added


def overdue(cfg: Config | None = None) -> pd.DataFrame:
    """Planned races whose date has passed without a matching activity: run on another
    day, not started, or never recorded. Yours to settle (set the status, or delete)."""
    races = store.table(cfg or load_config())
    return races[(races["status"] == "planned") & (races["date"] < today_ts())]
