"""What the run itself did on each section: time, pace, heart rate, climbing speed.

Only for tracks with timestamps (a recorded activity, or a GPX with times). Stops (an aid
station, a photo) are not running: each 10 m step counts at most the time of walking it at
MIN_MOVING_MS, so a five-minute stop adds seconds, not minutes, to a section.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Chosen (by Claude): slower than this is standing, not moving. A steep power hike is
# ~0.5 m/s horizontally, so 0.25 m/s leaves every real hike untouched.
MIN_MOVING_MS = 0.25
EFFORT_COLUMNS = ["moving_s", "pace_min_km", "avg_hr", "vam_m_h"]


def step_seconds(points: pd.DataFrame) -> np.ndarray | None:
    """Moving seconds of each step i -> i+1 (n - 1 values), or None without times."""
    if "time_s" not in points or points["time_s"].isna().all():
        return None
    dt = np.diff(points["time_s"].to_numpy())
    dd = np.diff(points["dist_m"].to_numpy())
    return np.clip(dt, 0.0, dd / MIN_MOVING_MS)


def _span(points: pd.DataFrame, km_from: float, km_to: float) -> slice:
    d = points["dist_m"].to_numpy() / 1000.0
    i = int(np.searchsorted(d, km_from - 1e-9))
    j = int(np.searchsorted(d, km_to - 1e-9))
    return slice(i, max(j, i + 1))


def section_effort(points: pd.DataFrame, sections: pd.DataFrame) -> pd.DataFrame | None:
    """moving_s, pace_min_km, avg_hr and vam_m_h (climbs only: metres up per hour) for each
    section row; None when the track has no times."""
    moving = step_seconds(points)
    if moving is None:
        return None
    hr = points["hr"].to_numpy() if "hr" in points else None
    rows = []
    for s in sections.itertuples():
        span = _span(points, s.from_km, s.to_km)
        secs = float(moving[span].sum())
        km = s.to_km - s.from_km
        heart = float(np.nanmean(hr[span])) if hr is not None and np.isfinite(hr[span]).any() else np.nan
        rows.append({
            "moving_s": secs,
            "pace_min_km": secs / 60.0 / km if km > 0 and secs > 0 else np.nan,
            "avg_hr": heart,
            "vam_m_h": s.d_plus_m / secs * 3600.0 if s.type == "climb" and secs > 0 else np.nan,
        })
    return pd.DataFrame(rows, index=sections.index)


def totals(points: pd.DataFrame) -> dict | None:
    """Moving and elapsed time, average moving pace and heart rate of the whole track."""
    moving = step_seconds(points)
    if moving is None:
        return None
    km = points["dist_m"].iat[-1] / 1000.0
    secs = float(moving.sum())
    hr = points["hr"] if "hr" in points else pd.Series(dtype=float)
    return {
        "moving_s": secs,
        "elapsed_s": float(points["time_s"].iat[-1] - points["time_s"].iat[0]),
        "pace_min_km": secs / 60.0 / km if km and secs else None,
        "avg_hr": float(hr.mean()) if hr.notna().any() else None,
    }


def point_pace(points: pd.DataFrame, window_m: float = 200.0) -> np.ndarray | None:
    """Moving pace (min/km) at each point, smoothed over `window_m`; None without times."""
    moving = step_seconds(points)
    if moving is None:
        return None
    step = float(np.median(np.diff(points["dist_m"]))) if len(points) > 1 else 10.0
    secs = np.append(moving, moving[-1:] if len(moving) else [0.0])
    n = max(1, int(round(window_m / step)))
    per_step = pd.Series(secs).rolling(n, center=True, min_periods=1).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(per_step > 0, per_step / 60.0 / (step / 1000.0), np.nan)
