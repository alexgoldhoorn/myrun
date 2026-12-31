"""A race plan against races already run: finish times scaled to the planned race, and the
pace per part as the watch recorded it.

Pure functions of their arguments: `races` is `store.table()`, streams are
`streams.activity_streams()`.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from myrun.races import planner, progress, store
from myrun.races.context import RIEGEL_EXPONENT
from myrun.routes.plan import km_effort

SHOWN = 3                     # chosen: more lines than this and the goal gets lost in the chart
NEAR_KM = 0.10                # chosen: a race within 10 % of the distance says something directly
SAME_RACE_KM = progress.SERIES_DISTANCE_TOLERANCE
# Chosen: kilometre 8 of a 10K is not kilometre 8 of a half, so paces per part are only laid
# side by side when the distances differ less than this.
PART_KM = 0.05
# Chosen: a recording further than this from the official distance or time holds something
# else as well (a warm-up, a watch stopped late), so its splits would be wrong.
RECORDING_TOLERANCE = 0.05
# Words in many race names, which do not tell which race it is.
COMMON_WORDS = frozenset("cursa carrera race run running mitja marato maraton marathon media half "
                         "trail popular nocturna night km".split())

COLUMNS = ["id", "name", "date", "km", "climb_m", "time_s", "scaled_s", "same_race", "activity_id"]


def _telling(name) -> frozenset:
    """The words that say which race it is; text in brackets is a remark, not a name."""
    words = progress._series_name(re.sub(r"\([^)]*\)", " ", str(name))).split()
    return frozenset(w for w in words if w not in COMMON_WORDS)


def is_same_race(name, other) -> bool:
    """Whether two names are of one race over the years: "Nassos 10K" and "Cursa dels Nassos"
    are, "Sant Silvestre del Masnou" and "Sant Silvestre Badalona" are not."""
    one, two = _telling(name), _telling(other)
    return bool(one and two) and (one <= two or two <= one)


def scaled(time_s: float, km: float, climb_m, to_km: float, to_climb_m, hilly: bool = False) -> float:
    """What a result is worth on another distance and climb, in seconds.

    On the road: Riegel's formula and the cost of the difference in climb, as in
    `planner.suggest`. Hilly: the same pace per km-effort; NaN when a climb is unknown."""
    known = not store.is_empty(climb_m) and not store.is_empty(to_climb_m)
    if hilly:
        return time_s * km_effort(to_km, to_climb_m) / km_effort(km, climb_m) if known else float("nan")
    seconds = time_s * (to_km / km) ** RIEGEL_EXPONENT
    return seconds * planner.climb_factor(to_climb_m / to_km - climb_m / km) if known else seconds


def earlier(races: pd.DataFrame, race: dict, distance_km: float, climb_m=None) -> pd.DataFrame:
    """The races run, to compare a plan for `race` with: its own result and earlier editions
    first, then the races nearest in distance (the newest first among equals)."""
    done = races[(races["status"] == "done")].copy()
    for column in ("official_time_s", "distance_km", "elevation_m"):
        done[column] = pd.to_numeric(done[column], errors="coerce")
    done = done[(done["official_time_s"] > 0) & (done["distance_km"] > 0)]
    rows = []
    for row in done.to_dict("records"):
        km, climb = row["distance_km"], row["elevation_m"]
        off = max(km / distance_km, distance_km / km) - 1
        hilly = (planner.is_hilly(race.get("type"), distance_km, climb_m)
                 or planner.is_hilly(row["type"], km, climb))
        rows.append({"id": int(row["id"]), "name": str(row["name"]).strip(), "date": row["date"],
                     "km": km, "climb_m": climb, "time_s": row["official_time_s"],
                     "scaled_s": scaled(row["official_time_s"], km, climb, distance_km, climb_m, hilly),
                     "same_race": row["id"] == race["id"] or (
                         off <= SAME_RACE_KM and is_same_race(row["name"], race["name"])),
                     "activity_id": None if store.is_empty(row["activity_id"]) else row["activity_id"],
                     "off": round(off, 2)})
    out = pd.DataFrame(rows, columns=[*COLUMNS, "off"])
    out = pd.concat([out[out["same_race"].astype(bool)].sort_values("date", ascending=False),
                     out[~out["same_race"].astype(bool)].sort_values(["off", "date"],
                                                                     ascending=[True, False])])
    return out[COLUMNS].reset_index(drop=True)


def first_choice(found: pd.DataFrame, distance_km: float, today: pd.Timestamp | None = None) -> list[int]:
    """The ids to show at first: the last two editions, then your best results at about this
    distance, the recent ones before the older ones. Never raced near it: the nearest ones."""
    today = (today or pd.Timestamp.now()).normalize()
    chosen = found.loc[found["same_race"].astype(bool), "id"].tolist()[:2]
    near = found[((found["km"] / distance_km - 1).abs() <= NEAR_KM) & found["scaled_s"].notna()
                 & ~found["id"].isin(chosen)]
    recent = near["date"] >= today - pd.Timedelta(days=planner.RESULT_MAX_AGE_DAYS)
    near = near.assign(old=~recent).sort_values(["old", "scaled_s"])
    chosen += near["id"].tolist()
    if not chosen:
        chosen = found.loc[found["scaled_s"].notna(), "id"].tolist()
    return [int(i) for i in chosen[:SHOWN]]


def recorded(stream: pd.DataFrame | None, km: float, time_s: float) -> planner.Schedule | None:
    """A race as the watch recorded it, stretched to its official distance and time. None
    without a recording, or with one that does not match the result."""
    if stream is None or stream.empty or stream["distance_m"].isna().all():
        return None
    points = stream[["distance_m", "time_s"]].astype(float).dropna()
    metres = np.maximum.accumulate(points["distance_m"].to_numpy())
    seconds = points["time_s"].to_numpy()
    if (len(metres) < 2 or abs(metres[-1] / 1000 / km - 1) > RECORDING_TOLERANCE
            or abs(seconds[-1] / time_s - 1) > RECORDING_TOLERANCE):
        return None
    last = np.append(np.diff(metres) > 0, True)               # standing still: the time you left
    return planner.Schedule(metres[last] / metres[-1] * km, seconds[last] / seconds[-1] * time_s,
                            frozenset())


def part_paces(run: planner.Schedule | None, table: pd.DataFrame) -> np.ndarray | None:
    """Seconds per km of a recorded race over the parts of a plan, or None when the race was
    not about as long. A small difference is spread out over the course."""
    if run is None:
        return None
    ends = table["to_km"].to_numpy(float)
    stretch = float(run.km[-1]) / ends[-1]
    if abs(stretch - 1) > PART_KM:
        return None
    return planner.splits(run, ends * stretch)["pace_s"].to_numpy()
