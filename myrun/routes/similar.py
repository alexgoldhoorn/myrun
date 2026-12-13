"""Runs and races most like a route, and the time range they suggest for it.

Likeness is distance (as a ratio, so 20 vs 22 km is as close as 40 vs 44 km), climbing
per km, and age: an older run says less about today's fitness. The time range takes the pace per km-effort (km + D+/100) of the closest runs and
applies it to the route's km-effort: races give a race-effort range, training runs a
training-effort range. It is an estimate from your own history, labelled as such, not the
personal model the spec's phase 3 describes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from myrun.routes.plan import km_effort

TOP = 5
# Chosen (by Claude): 10 m/km of difference in climbing weighs like a 40 % distance difference
# (a flat run says little about a hilly route, even a recent one).
CLIMB_SCALE = 10.0 / np.log(1.4)
MIN_KM = 3.0
# Chosen (by Claude): a year of age weighs like a 10 % distance difference.
AGE_PER_YEAR = 0.1


def _likeness(km: pd.Series, dplus: pd.Series, route_km: float, route_dplus: float) -> pd.Series:
    """Smaller is more alike."""
    climb_route = route_dplus / route_km if route_km else 0.0
    climb = dplus / km
    return np.abs(np.log(km / route_km)) + np.abs(climb - climb_route) / CLIMB_SCALE


def _rank(df: pd.DataFrame, route_km: float, route_dplus: float,
          today: pd.Timestamp | None = None, skip_day=None) -> pd.DataFrame:
    df = df[(df["km"] >= MIN_KM) & (df["dplus"] >= 0) & (df["seconds"] > 0)].copy()
    if skip_day is not None:
        df = df[pd.to_datetime(df["date"]).dt.normalize() != pd.Timestamp(skip_day).normalize()]
    if df.empty:
        return df
    today = today or pd.Timestamp.now()
    age = (today.tz_localize(None) - pd.to_datetime(df["date"]).dt.tz_localize(None)).dt.days / 365.25
    df["likeness"] = (_likeness(df["km"], df["dplus"], route_km, route_dplus)
                      + AGE_PER_YEAR * age.clip(lower=0).fillna(5))
    df["s_per_km_effort"] = df["seconds"] / [km_effort(k, d) for k, d in zip(df["km"], df["dplus"])]
    return df.nsmallest(TOP, "likeness")


def runs_like(acts: pd.DataFrame, route_km: float, route_dplus: float, *,
              sports=("TrailRun",), exclude_id: str | None = None,
              today: pd.Timestamp | None = None) -> pd.DataFrame:
    """The TOP activities of the given sports most like the route (moving time)."""
    if acts is None or acts.empty:
        return pd.DataFrame()
    df = acts[acts["sport"].isin(sports)]
    if exclude_id is not None:
        df = df[df["activity_id"].astype(str).str.removeprefix("activity-") != str(exclude_id)]
    df = pd.DataFrame({"activity_id": df["activity_id"], "name": df["name"], "date": df["start"],
                       "km": df["distance_km"], "dplus": df["elevation_m"],
                       "seconds": df["duration_min"] * 60.0})
    return _rank(df.dropna(subset=["km", "dplus", "seconds"]), route_km, route_dplus, today)


def races_like(races: pd.DataFrame | None, route_km: float, route_dplus: float, *,
               skip_day=None, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """The TOP races of the race log most like the route (official time)."""
    need = {"name", "date", "distance_km", "elevation_m", "official_time_s"}
    if races is None or races.empty or not need <= set(races):
        return pd.DataFrame()
    df = pd.DataFrame({"name": races["name"].astype(str).str.strip(), "date": races["date"],
                       "km": pd.to_numeric(races["distance_km"], errors="coerce"),
                       "dplus": pd.to_numeric(races["elevation_m"], errors="coerce"),
                       "seconds": pd.to_numeric(races["official_time_s"], errors="coerce")})
    df = df.drop_duplicates(subset=["date", "km", "dplus"])     # the log repeats some rows
    return _rank(df.dropna(subset=["km", "dplus", "seconds"]), route_km, route_dplus, today,
                 skip_day)


def estimate(similar: pd.DataFrame, route_km: float, route_dplus: float) -> tuple[float, float, float] | None:
    """(fast, middle, slow) seconds for the route: the 25th, 50th and 75th percentile of the
    similar runs' pace per km-effort times the route's km-effort; None with under 2 runs."""
    if similar is None or len(similar) < 2:
        return None
    effort = km_effort(route_km, route_dplus)
    q = similar["s_per_km_effort"].quantile([0.25, 0.5, 0.75]).to_numpy() * effort
    return float(q[0]), float(q[1]), float(q[2])
