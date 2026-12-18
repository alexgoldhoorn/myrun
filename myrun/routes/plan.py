"""A race plan: the legs between aid stations, with a target time split over them.

Marks come from the GPX's waypoints (placed at the nearest point of the route) or are typed
in as "km name" lines. A target finish time is shared out by km-effort (km + D+/100 m, the
usual trail rule of thumb: 100 m of climbing costs about one flat kilometre), so a leg with
a big climb gets more time than a flat one of the same length. It is an estimate to plan
with, not a prediction.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from myrun.routes.profile import climb_totals
from myrun.routes.track import haversine_m

CLIMB_M_PER_KM = 100.0     # km-effort: 100 m up counts as 1 km


def km_effort(km: float, d_plus_m: float) -> float:
    return km + d_plus_m / CLIMB_M_PER_KM


def waypoint_km(points: pd.DataFrame, waypoints) -> list[dict]:
    """[{name, km}] for each (name, lat, lon), at the nearest route point, in route order.
    A waypoint more than 500 m from the route is left out (not on this course)."""
    lat, lon = points["lat"].to_numpy(), points["lon"].to_numpy()
    out = []
    for name, wlat, wlon in waypoints:
        d = haversine_m(lat, lon, wlat, wlon)
        i = int(np.argmin(d))
        if d[i] <= 500:
            out.append({"name": str(name), "km": round(float(points["dist_m"].iat[i]) / 1000.0, 2)})
    return sorted(out, key=lambda w: w["km"])


def parse_marks(text: str, total_km: float) -> list[dict]:
    """'12.5 Aid 1' lines (comma or dot decimals) -> [{name, km}] within the route, sorted."""
    marks = []
    for line in (text or "").splitlines():
        m = re.match(r"\s*(\d+(?:[.,]\d+)?)\s*(?:km)?\s*[-:]?\s*(.*)", line)
        if not m:
            continue
        km = float(m.group(1).replace(",", "."))
        if 0 < km < total_km:
            marks.append({"name": m.group(2).strip() or f"km {km:g}", "km": km})
    return sorted(marks, key=lambda w: w["km"])


def format_marks(marks: list[dict]) -> str:
    return "\n".join(f"{w['km']:g} {w['name']}" for w in marks)


def parse_duration(text: str) -> float | None:
    """'5:30' or '5:30:00' or '330' (minutes) -> seconds; None when empty or unreadable."""
    text = (text or "").strip()
    if not text:
        return None
    parts = text.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 1:
        return nums[0] * 60.0
    if len(nums) == 2:
        return nums[0] * 3600.0 + nums[1] * 60.0
    if len(nums) == 3:
        return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
    return None


def clock(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}"


def legs(points: pd.DataFrame, marks: list[dict], target_s: float | None = None,
         factors=None) -> pd.DataFrame:
    """One row per leg from start to finish through the marks: km, D+/D-, km-effort, the
    two most common trail types, and with a target the leg time and the time of day offset
    at its end (cumulative).

    `factors` (one per point, NaN where unknown; from terrain.point_factors) is how much
    slower than the gradient you have been there before: each leg's km-effort is then
    weighted by its average (unknown counts as 1), and `terrain_pct` says by how much."""
    dist = points["dist_m"].to_numpy() / 1000.0
    ele = points["ele"].to_numpy()
    total = float(dist[-1])
    stops = [{"name": "Start", "km": 0.0}] + [m for m in marks if 0 < m["km"] < total] \
        + [{"name": "Finish", "km": total}]
    rows = []
    for a, b in zip(stops[:-1], stops[1:]):
        sel = (dist >= a["km"] - 1e-9) & (dist <= b["km"] + 1e-9)
        up, down = climb_totals(ele[sel]) if sel.sum() >= 2 else (0.0, 0.0)
        up = 0.0 if not np.isfinite(up) else up
        down = 0.0 if not np.isfinite(down) else down
        km = b["km"] - a["km"]
        row = {"from": a["name"], "to": b["name"], "at_km": round(b["km"], 2), "km": km,
               "d_plus_m": up, "d_minus_m": down, "km_effort": km_effort(km, up)}
        if factors is not None:
            f = np.asarray(factors, dtype=float)[sel]
            weight = float(np.exp(np.mean(np.log(np.where(np.isfinite(f), f, 1.0))))) if len(f) else 1.0
            row["terrain_pct"] = (weight - 1) * 100
            row["weight"] = row["km_effort"] * weight
        if "trail_type" in points:
            mix = points.loc[sel, "trail_type"].value_counts(normalize=True)
            row["trail"] = ", ".join(f"{t} {share:.0%}" for t, share in mix.head(2).items())
        rows.append(row)
    out = pd.DataFrame(rows)
    if target_s and len(out):
        w = out["weight"] if "weight" in out else out["km_effort"]
        share = w / w.sum()
        out["leg_s"] = share * target_s
        out["cum_s"] = out["leg_s"].cumsum()
        out["leg_time"] = out["leg_s"].map(clock)
        out["at_time"] = out["cum_s"].map(clock)
    return out


def arrival_s(points: pd.DataFrame, target_s: float, factors=None) -> np.ndarray:
    """Seconds from the start at which each point is reached when `target_s` is shared out
    the way `legs` does it: by km-effort of each step (and the terrain factor, if given)."""
    dist = points["dist_m"].to_numpy()
    ele = points["ele"].to_numpy()
    if len(dist) < 2:
        return np.zeros(len(dist))
    w = np.diff(dist) / 1000.0 + np.clip(np.nan_to_num(np.diff(ele)), 0, None) / CLIMB_M_PER_KM
    if factors is not None:
        f = np.asarray(factors, dtype=float)[:-1]
        w = w * np.where(np.isfinite(f), f, 1.0)
    cum = np.concatenate([[0.0], np.cumsum(w)])
    return cum / cum[-1] * target_s if cum[-1] > 0 else np.zeros(len(dist))
