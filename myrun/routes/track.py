"""Route input: a GPX file or a recorded activity, cleaned and resampled to a fixed step.

A track is a list of points (latitude, longitude, and the height the file or watch recorded).
`resample` turns it into one row per `step_m` metres along the route, which every later step
works on, so a section's length is a count of rows times the step.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from myrun.config import Config, load_config
from myrun.stravadb import decode_blob, open_db

EARTH_RADIUS_M = 6_371_008.8
DEFAULT_STEP_M = 10.0          # spec: 10 m, configurable 10-20 m
MIN_STEP_M, MAX_STEP_M = 5.0, 50.0
# Chosen (by Claude): points closer than this to the previous kept point are GPS standstill
# noise; keeping them adds nothing to the shape and makes speed outliers look huge.
DUPLICATE_M = 0.5
# Chosen (by Claude): 12 m/s (43 km/h) is far above any running or hiking speed, so a jump
# faster than that between two recorded samples is a GPS glitch.
MAX_SPEED_MS = 12.0
# Chosen (by Claude): without timestamps (route GPX), a point that sits this far off the line
# between its neighbours while they are close together is a spike.
SPIKE_M = 200.0


class TrackError(ValueError):
    """The input has no usable points."""


@dataclass(frozen=True)
class Track:
    name: str
    source: str                      # "gpx:<path>" or "activity:<id>"
    lat: np.ndarray
    lon: np.ndarray
    ele: np.ndarray                  # recorded height (m); NaN where the input has none
    time_s: np.ndarray | None = None  # seconds from start, when the input has timestamps
    hr: np.ndarray | None = None      # heart rate (bpm) per point, when recorded
    waypoints: tuple = ()             # ((name, lat, lon), ...): a GPX's <wpt>, e.g. aid stations

    def __len__(self) -> int:
        return len(self.lat)


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in metres, element-wise."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def from_gpx(path: str | Path) -> Track:
    """Read the track points of a GPX file (all tracks and segments joined, in order); a file
    with only a <rte> (a planned route) gives its route points."""
    import gpxpy

    path = Path(path).expanduser()
    with path.open() as handle:
        gpx = gpxpy.parse(handle)
    points = [p for t in gpx.tracks for s in t.segments for p in s.points]
    if not points:
        points = [p for r in gpx.routes for p in r.points]
    if not points:
        raise TrackError(f"{path.name}: no track or route points")
    name = next((t.name for t in gpx.tracks if t.name), None) or gpx.name or path.stem
    times = [p.time for p in points]
    time_s = None
    if all(t is not None for t in times):
        time_s = np.array([(t - times[0]).total_seconds() for t in times], dtype=float)
    waypoints = tuple((w.name or w.description or f"point {i + 1}", w.latitude, w.longitude)
                      for i, w in enumerate(gpx.waypoints))
    return Track(
        name=name, source=f"gpx:{path}",
        lat=np.array([p.latitude for p in points], dtype=float),
        lon=np.array([p.longitude for p in points], dtype=float),
        ele=np.array([np.nan if p.elevation is None else p.elevation for p in points], dtype=float),
        time_s=time_s, waypoints=waypoints,
    )


def from_activity(activity_id: str, *, cfg: Config | None = None) -> Track:
    """A recorded activity from the local Strava mirror (latlng, altitude and time streams)."""
    cfg = cfg or load_config()
    key = activity_id if str(activity_id).startswith("activity-") else f"activity-{activity_id}"
    with closing(open_db(cfg)) as conn:
        rows = dict(conn.execute(
            "SELECT streamType, CAST(data AS BLOB) FROM ActivityStream WHERE activityId = ? "
            "AND streamType IN ('latlng', 'altitude', 'time', 'heartrate')", (key,)).fetchall())
        named = conn.execute("SELECT name FROM Activity WHERE activityId = ?", (key,)).fetchone()
    if named is None:
        raise TrackError(f"{key}: not in the Strava database")
    latlng = decode_blob(rows.get("latlng")) if rows.get("latlng") else None
    if not latlng:
        raise TrackError(f"{key}: has no GPS stream")
    coords = np.array(latlng, dtype=float)
    n = len(coords)
    altitude = decode_blob(rows["altitude"]) if rows.get("altitude") else None
    ele = np.array(altitude, dtype=float) if altitude and len(altitude) == n else np.full(n, np.nan)
    time = decode_blob(rows["time"]) if rows.get("time") else None
    time_s = np.array(time, dtype=float) if time and len(time) == n else None
    heart = decode_blob(rows["heartrate"]) if rows.get("heartrate") else None
    hr = np.array(heart, dtype=float) if heart and len(heart) == n else None
    return Track(name=named[0] or key, source=f"activity:{key}", lat=coords[:, 0],
                 lon=coords[:, 1], ele=ele, time_s=time_s, hr=hr)


def clean(track: Track) -> Track:
    """Drop standstill duplicates and GPS jumps."""
    lat, lon, ele, time_s, hr = track.lat, track.lon, track.ele, track.time_s, track.hr
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    lat, lon, ele = lat[ok], lon[ok], ele[ok]
    time_s = time_s[ok] if time_s is not None else None
    hr = hr[ok] if hr is not None else None

    keep = [0]
    for i in range(1, len(lat)):
        j = keep[-1]
        step = haversine_m(lat[j], lon[j], lat[i], lon[i])
        if step < DUPLICATE_M:
            continue
        if time_s is not None:
            dt = time_s[i] - time_s[j]
            if dt > 0 and step / dt > MAX_SPEED_MS:
                continue
        keep.append(i)
    idx = np.array(keep)
    lat, lon, ele = lat[idx], lon[idx], ele[idx]
    time_s = time_s[idx] if time_s is not None else None
    hr = hr[idx] if hr is not None else None

    if time_s is None and len(lat) >= 3:
        # A spike: far from both neighbours, while the neighbours are close to each other.
        before = haversine_m(lat[:-2], lon[:-2], lat[1:-1], lon[1:-1])
        after = haversine_m(lat[1:-1], lon[1:-1], lat[2:], lon[2:])
        across = haversine_m(lat[:-2], lon[:-2], lat[2:], lon[2:])
        spike = (before > SPIKE_M) & (after > SPIKE_M) & (across < SPIKE_M / 2)
        mask = np.concatenate([[True], ~spike, [True]])
        lat, lon, ele = lat[mask], lon[mask], ele[mask]
        hr = hr[mask] if hr is not None else None

    if len(lat) < 2:
        raise TrackError(f"{track.name}: fewer than two usable points")
    return Track(track.name, track.source, lat, lon, ele, time_s, hr, track.waypoints)


def resample(track: Track, step_m: float = DEFAULT_STEP_M) -> pd.DataFrame:
    """One row every `step_m` metres along the track: dist_m, lat, lon, ele_raw (linear
    interpolation between recorded points; ele_raw stays NaN when the input has no heights),
    plus time_s and hr when the track has them."""
    if not MIN_STEP_M <= step_m <= MAX_STEP_M:
        raise ValueError(f"step_m must be between {MIN_STEP_M:g} and {MAX_STEP_M:g} m")
    seg = haversine_m(track.lat[:-1], track.lon[:-1], track.lat[1:], track.lon[1:])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < 2 * step_m:
        raise TrackError(f"{track.name}: route is only {total:.0f} m long")
    dist = np.arange(0.0, total, step_m)
    if total - dist[-1] > step_m / 2:
        dist = np.append(dist, total)
    out = pd.DataFrame({
        "dist_m": dist,
        "lat": np.interp(dist, cum, track.lat),
        "lon": np.interp(dist, cum, track.lon),
    })
    has_ele = np.isfinite(track.ele)
    if has_ele.sum() >= 2:
        out["ele_raw"] = np.interp(dist, cum[has_ele], track.ele[has_ele])
    else:
        out["ele_raw"] = np.nan
    if track.time_s is not None:
        out["time_s"] = np.interp(dist, cum, np.maximum.accumulate(track.time_s))
    if track.hr is not None and np.isfinite(track.hr).sum() >= 2:
        ok = np.isfinite(track.hr) & (track.hr > 0)
        out["hr"] = np.interp(dist, cum[ok], track.hr[ok]) if ok.sum() >= 2 else np.nan
    return out
