"""Shade, sun and weather along a route at a given start: what the map cannot say about the
day itself.

- Land cover per point from ESA WorldCover (10 m, 2021): trees, shrubs, grass, bare, built-up.
  Trees within ~15 m count as shade. Tiles are 3°x3°, ~50 MB, kept under
  `<cache_dir>/landcover/` (licence CC BY 4.0: © ESA WorldCover project 2021, contains
  modified Copernicus Sentinel data).
- The sun's height and direction at the time you pass each point (NOAA's formulas), and
  whether the terrain blocks it: the DEM is sampled up to 2 km towards the sun from each
  point, and a ridge higher than the sun puts the point in shadow (a north slope in
  winter, a valley floor early on).
- The weather from Open-Meteo (open data, no key) at the route's lowest and highest point,
  hour by hour, with the temperature between them by height: the forecast up to 15 days
  ahead, the ERA5 reanalysis for a past day, and further ahead the median of the same week
  over the last five years ("typical", not a forecast). Locations are sent rounded to 0.01°.

A point is "in sun" when the sun is up, no terrain blocks it and trees do not cover it. That
is for a clear sky: the cloud cover of the hour is given beside it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from myrun.routes.dem import DemError, cached_download

log = logging.getLogger(__name__)

WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_{name}_Map.tif")
WORLDCOVER_ATTRIBUTION = "Land cover © ESA WorldCover project 2021 (CC BY 4.0)"
WEATHER_ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)"
LAND = {10: "trees", 20: "shrubs", 30: "grass", 40: "cropland", 50: "built-up", 60: "bare",
        70: "snow", 80: "water", 90: "wetland", 95: "mangroves", 100: "moss"}
TREE_SHADE = 0.5           # trees on at least half the pixels around a point: shade
SHADE_RADIUS_PX = 1        # 3x3 pixels of 10 m around the point
HORIZON_M = (30, 60, 100, 160, 250, 400, 600, 900, 1300, 2000)
EYE_M = 1.7
SUN_STEP_M = 50.0          # the terrain shadow is computed every 50 m and carried between
FORECAST_DAYS = 15
ARCHIVE_LAG_DAYS = 6       # ERA5 reaches up to ~5 days ago
TYPICAL_YEARS = 5
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ("temperature_2m", "apparent_temperature", "relative_humidity_2m", "precipitation",
          "cloud_cover", "wind_speed_10m", "wind_gusts_10m")
FORECAST_EXTRA = ("precipitation_probability",)
TIMEOUT_S = 20
FORECAST_TTL_S = 3600
HOT_FEELS_C = 24.0         # a leg in sun at least half the time and feeling this warm: "hot"


class WeatherError(RuntimeError):
    """Open-Meteo could not be reached or answered something unusable."""


# ---- land cover -----------------------------------------------------------------------------

def _wc_name(lat_floor3: int, lon_floor3: int) -> str:
    ns, ew = ("N" if lat_floor3 >= 0 else "S"), ("E" if lon_floor3 >= 0 else "W")
    return f"{ns}{abs(lat_floor3):02d}{ew}{abs(lon_floor3):03d}"


def land_cover(lat, lon, cache_dir: Path) -> pd.DataFrame:
    """Per point: `land` (the class at the point, "unknown" off the tiles) and `trees`
    (share of tree pixels in the 3x3 around it). Raises DemError when a tile cannot be
    downloaded right now."""
    import rasterio
    from rasterio.windows import Window

    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    n = len(lat)
    land = np.full(n, "unknown", dtype=object)
    trees = np.full(n, np.nan)
    keys = np.stack([np.floor(lat / 3) * 3, np.floor(lon / 3) * 3], axis=1).astype(int)
    folder = Path(cache_dir) / "landcover" / "worldcover-2021"
    r = SHADE_RADIUS_PX
    for la, lo in {tuple(k) for k in keys}:
        sel = (keys[:, 0] == la) & (keys[:, 1] == lo)
        name = _wc_name(la, lo)
        path = cached_download(WORLDCOVER_URL.format(name=name), folder / f"{name}.tif",
                               f"land cover tile {name}")
        if path is None:
            continue
        with rasterio.open(path) as src:
            cols, rows = ~src.transform @ (lon[sel], lat[sel])
            rows, cols = np.floor(rows).astype(int), np.floor(cols).astype(int)
            r0 = int(np.clip(rows.min() - r - 1, 0, src.height - 1))
            c0 = int(np.clip(cols.min() - r - 1, 0, src.width - 1))
            r1 = int(np.clip(rows.max() + r + 2, r0 + 1, src.height))
            c1 = int(np.clip(cols.max() + r + 2, c0 + 1, src.width))
            grid = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
        rr, cc = rows - r0, cols - c0
        h, w = grid.shape
        centre = grid[np.clip(rr, 0, h - 1), np.clip(cc, 0, w - 1)]
        count = np.zeros(len(rr))
        for dr in range(-r, r + 1):
            for dc in range(-r, r + 1):
                count += grid[np.clip(rr + dr, 0, h - 1), np.clip(cc + dc, 0, w - 1)] == 10
        land[sel] = [LAND.get(int(v), "unknown") for v in centre]
        trees[sel] = count / (2 * r + 1) ** 2
    return pd.DataFrame({"land": land, "trees": trees})


# ---- the sun ------------------------------------------------------------------------------

def sun_position(when_utc, lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """Sun elevation and azimuth (degrees, azimuth clockwise from north) for UTC times
    (datetime64 or pandas) at each lat/lon. NOAA's approximation, good to well under a
    degree."""
    t = pd.to_datetime(pd.Series(np.atleast_1d(when_utc)))
    lat, lon = np.broadcast_arrays(np.atleast_1d(np.asarray(lat, float)),
                                   np.atleast_1d(np.asarray(lon, float)))
    jd = t.map(pd.Timestamp.to_julian_date).to_numpy(dtype=float)
    jc = (jd - 2451545.0) / 36525.0
    l0 = np.mod(280.46646 + jc * (36000.76983 + jc * 0.0003032), 360)
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    mr = np.radians(m)
    c = (np.sin(mr) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
         + np.sin(2 * mr) * (0.019993 - 0.000101 * jc) + np.sin(3 * mr) * 0.000289)
    true_long = l0 + c
    omega = 125.04 - 1934.136 * jc
    app_long = true_long - 0.00569 - 0.00478 * np.sin(np.radians(omega))
    obliq = (23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
             + 0.00256 * np.cos(np.radians(omega)))
    decl = np.degrees(np.arcsin(np.sin(np.radians(obliq)) * np.sin(np.radians(app_long))))
    y = np.tan(np.radians(obliq / 2)) ** 2
    l0r = np.radians(l0)
    eq_time = 4 * np.degrees(y * np.sin(2 * l0r) - 2 * e * np.sin(mr)
                             + 4 * e * y * np.sin(mr) * np.cos(2 * l0r)
                             - 0.5 * y * y * np.sin(4 * l0r) - 1.25 * e * e * np.sin(2 * mr))
    minutes = (t.dt.hour * 60 + t.dt.minute + t.dt.second / 60).to_numpy(dtype=float)
    true_solar = np.mod(minutes + eq_time + 4 * lon, 1440)
    hour_angle = np.where(true_solar / 4 < 0, true_solar / 4 + 180, true_solar / 4 - 180)
    latr, declr, har = np.radians(lat), np.radians(decl), np.radians(hour_angle)
    cos_zen = np.clip(np.sin(latr) * np.sin(declr) + np.cos(latr) * np.cos(declr) * np.cos(har), -1, 1)
    zen = np.arccos(cos_zen)
    elev = 90 - np.degrees(zen)
    az_den = np.cos(latr) * np.sin(zen)
    with np.errstate(divide="ignore", invalid="ignore"):
        az_cos = np.clip((np.sin(latr) * np.cos(zen) - np.sin(declr)) / az_den, -1, 1)
    az = np.degrees(np.arccos(az_cos))
    az = np.where(har > 0, np.mod(az + 180, 360), np.mod(540 - az, 360))
    return elev, az


def terrain_blocks_sun(heights, lat, lon, ele, sun_el, sun_az) -> np.ndarray:
    """True where the terrain towards the sun rises above it (per point). `heights` is a
    DEM's heights(lat, lon); NaN heights (no tile) never block."""
    lat, lon, ele = (np.asarray(a, float) for a in (lat, lon, ele))
    sun_el, sun_az = np.asarray(sun_el, float), np.asarray(sun_az, float)
    d = np.asarray(HORIZON_M, float)
    az = np.radians(sun_az)[:, None]
    dlat = d[None, :] * np.cos(az) / 111_320.0
    dlon = d[None, :] * np.sin(az) / (111_320.0 * np.cos(np.radians(lat))[:, None])
    h = np.asarray(heights((lat[:, None] + dlat).ravel(), (lon[:, None] + dlon).ravel()),
                   float).reshape(len(lat), len(d))
    angle = np.degrees(np.arctan((h - ele[:, None] - EYE_M) / d[None, :]))
    horizon = np.nanmax(np.where(np.isfinite(angle), angle, -90.0), axis=1)
    return horizon > sun_el


def to_utc(local: pd.Series, tz: str | None = None) -> pd.Series:
    """Naive local times -> naive UTC, in time zone `tz` (an IANA name, e.g. the route's from
    Open-Meteo) or, without one, this machine's; each date with its own summer/winter
    offset (the repeated autumn hour is taken as summer time)."""
    local = pd.to_datetime(local).dt.floor("s")
    if tz:
        aware = local.dt.tz_localize(tz, ambiguous=np.ones(len(local), dtype=bool),
                                     nonexistent="shift_forward")
        return aware.dt.tz_convert("UTC").dt.tz_localize(None)
    return local.map(lambda t: t.to_pydatetime().astimezone().astimezone(timezone.utc)
                     .replace(tzinfo=None))


def sun_along(points: pd.DataFrame, when_local: pd.Series, heights=None,
              tz: str | None = None) -> pd.DataFrame:
    """Per point at its local time (time zone `tz`, else this machine's): sun_el, sun_az,
    blocked (terrain), and day (sun up). `heights` (a DEM's heights function) adds the
    terrain shadow; without it nothing blocks."""
    utc = to_utc(when_local, tz)
    el, az = sun_position(utc.to_numpy(), points["lat"].to_numpy(), points["lon"].to_numpy())
    blocked = np.zeros(len(points), dtype=bool)
    day = el > 0
    if heights is not None and day.any():
        step = float(np.median(np.diff(points["dist_m"]))) if len(points) > 1 else 10.0
        every = max(1, int(round(SUN_STEP_M / max(step, 1.0))))
        idx = np.flatnonzero(day)[::every]
        sub = points.iloc[idx]
        b = terrain_blocks_sun(heights, sub["lat"], sub["lon"], sub["ele"], el[idx], az[idx])
        # carry each sampled answer forward to the next sample
        filled = pd.Series(np.nan, index=range(len(points)))
        filled.iloc[idx] = b.astype(float)
        blocked = filled.ffill().bfill().fillna(0).to_numpy().astype(bool) & day
    return pd.DataFrame({"sun_el": el, "sun_az": az, "day": day, "blocked": blocked},
                        index=points.index)


# ---- weather ------------------------------------------------------------------------------

def _get_json(url: str, cache: Path | None, ttl_s: float | None) -> dict:
    key = cache / (hashlib.sha1(url.encode()).hexdigest() + ".json") if cache else None
    if key and key.is_file() and (ttl_s is None or time.time() - key.stat().st_mtime < ttl_s):
        try:
            return json.loads(key.read_text())
        except ValueError:
            pass
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as exc:
        raise WeatherError(f"Open-Meteo answered HTTP {exc.code}: "
                           f"{exc.read().decode(errors='replace')[:160]}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise WeatherError(f"Open-Meteo not reachable: {exc}") from exc
    if key:
        key.parent.mkdir(parents=True, exist_ok=True)
        tmp = key.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(key)
    return data


def _query(base: str, places: list[tuple[float, float, float]], start: date, end: date,
           variables, cache: Path | None, ttl_s: float | None) -> tuple[list[pd.DataFrame], str | None]:
    params = {
        "latitude": ",".join(f"{p[0]:.2f}" for p in places),
        "longitude": ",".join(f"{p[1]:.2f}" for p in places),
        "elevation": ",".join(f"{p[2]:.0f}" for p in places),
        "hourly": ",".join(variables), "timezone": "auto",
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "wind_speed_unit": "kmh",
    }
    data = _get_json(f"{base}?{urllib.parse.urlencode(params)}", cache, ttl_s)
    replies = data if isinstance(data, list) else [data]
    if len(replies) != len(places) or any("hourly" not in r for r in replies):
        raise WeatherError(f"Open-Meteo: unexpected answer ({str(data)[:160]})")
    frames = []
    for r in replies:
        f = pd.DataFrame(r["hourly"]).assign(time=lambda d: pd.to_datetime(d["time"])).set_index("time")
        frames.append(f[~f.index.duplicated()])          # the repeated autumn hour
    return frames, replies[0].get("timezone")


def weather(places: list[tuple[float, float, float]], day: date, *, cache: Path | None = None,
            today: date | None = None, days: int = 1) -> tuple[list[pd.DataFrame], str, str | None]:
    """Hourly weather (local time of the place) at each (lat, lon, elevation) for `day`
    (and the next `days`-1): one DataFrame per place, where it came from ("forecast",
    "reanalysis (ERA5)", "typical: ..."), and the place's time zone (IANA name)."""
    today = today or date.today()
    end = day + timedelta(days=days - 1)
    last_archive = today - timedelta(days=ARCHIVE_LAG_DAYS)
    if day <= last_archive:             # a past day (hours after the archive's end stay empty)
        frames, tz = _query(ARCHIVE_URL, places, day, min(end, last_archive), HOURLY, cache, None)
        return frames, "reanalysis (ERA5)", tz
    if end <= today + timedelta(days=FORECAST_DAYS):
        frames, tz = _query(FORECAST_URL, places, day, end, HOURLY + FORECAST_EXTRA, cache,
                            FORECAST_TTL_S)
        return frames, "forecast", tz
    # Too far ahead: the same week in the last years the archive has in full, median per
    # hour of each day of the route (each day pooled over its own +-3 days).
    def shifted(y):
        try:
            return day.replace(year=y)
        except ValueError:                      # 29 February
            return day.replace(year=y, day=28)
    years, y = [], day.year
    while len(years) < TYPICAL_YEARS and y > day.year - 50:
        y -= 1
        if shifted(y) + timedelta(days=days - 1 + 3) <= last_archive:
            years.append(y)
    per_place: list[list[pd.DataFrame]] = [[] for _ in places]
    tz = None
    for y in years:
        d0 = shifted(y)
        frames, tz = _query(ARCHIVE_URL, places, d0 - timedelta(days=3),
                            d0 + timedelta(days=3 + days - 1), HOURLY, cache, None)
        for i, f in enumerate(frames):
            diff = np.asarray((f.index.normalize() - pd.Timestamp(d0)).days)
            for k in range(days):
                part = f[np.abs(diff - k) <= 3].copy()
                part["offset"], part["hour"] = k, part.index.hour
                per_place[i].append(part)
    out = []
    for frames in per_place:
        med = pd.concat(frames).groupby(["offset", "hour"]).median(numeric_only=True)
        med.index = [pd.Timestamp(day) + pd.Timedelta(days=int(o), hours=int(h)) for o, h in med.index]
        out.append(med.rename_axis("time"))
    return out, f"typical: median of the same week in {years[-1]}-{years[0]}", tz


# ---- along the route ------------------------------------------------------------------------

def conditions(points: pd.DataFrame, arrival_s: np.ndarray, start: datetime, *, cache_dir: Path,
               heights=None, fetch_weather: bool = True, today: date | None = None
               ) -> tuple[pd.DataFrame, dict]:
    """Per point: land, trees, sun_el, day, blocked, in_sun, and (with weather) temp_c,
    feels_c, wind_kmh, gusts_kmh, cloud_pct, rain_mm, rain_pct. Plus info: notes and the
    weather source. Each part that fails (a tile, the network) leaves a note and NaNs."""
    notes: list[str] = []
    if start.tzinfo is not None:            # local wall-clock time is what is meant
        start = start.replace(tzinfo=None)
    info: dict = {"start": start.isoformat(timespec="minutes"), "notes": notes}
    when = pd.Series(pd.Timestamp(start) + pd.to_timedelta(np.asarray(arrival_s, float), unit="s"),
                     index=points.index)
    out = pd.DataFrame({"time": when}, index=points.index)
    try:
        lc = land_cover(points["lat"], points["lon"], cache_dir)
        out["land"], out["trees"] = lc["land"].to_numpy(), lc["trees"].to_numpy()
    except (DemError, OSError) as exc:
        notes.append(f"land cover unavailable ({exc}); tree shade left out")
        out["land"], out["trees"] = "unknown", np.nan
    for col in ("temp_c", "feels_c", "wind_kmh", "gusts_kmh", "cloud_pct", "rain_mm", "rain_pct"):
        out[col] = np.nan
    if fetch_weather:
        try:
            _add_weather(points, out, start, cache_dir, info, today)
        except WeatherError as exc:
            notes.append(f"weather unavailable: {exc}")
    tz = info.get("timezone")
    if not tz:
        notes.append("times taken in this machine's time zone (the route's was not known)")
    try:
        sun = sun_along(points, when, heights, tz)
    except (DemError, OSError) as exc:
        notes.append(f"terrain shadow unavailable ({exc})")
        sun = sun_along(points, when, None, tz)
    out = out.join(sun)
    shaded_by_trees = out["trees"].fillna(0).to_numpy() >= TREE_SHADE
    out["in_sun"] = out["day"] & ~out["blocked"] & ~shaded_by_trees
    return out, info


def _add_weather(points, out, start, cache_dir, info, today):
    ele = points["ele"].to_numpy(dtype=float)
    if not np.isfinite(ele).any():
        raise WeatherError("the route has no heights")
    lo, hi = int(np.nanargmin(ele)), int(np.nanargmax(ele))
    places = [(points["lat"].iat[i], points["lon"].iat[i], float(ele[i])) for i in (lo, hi)]
    last = out["time"].max()
    days = (last.normalize() - pd.Timestamp(start.date())).days + 1
    frames, source, tz = weather(places, start.date(), cache=Path(cache_dir) / "weather",
                                 today=today, days=max(1, days))
    info["weather_source"], info["timezone"] = source, tz
    hour = out["time"].dt.floor("h")
    e_lo, e_hi = places[0][2], places[1][2]
    share = np.clip((ele - e_lo) / (e_hi - e_lo), 0, 1) if e_hi > e_lo else np.zeros(len(ele))
    pairs = {"temp_c": "temperature_2m", "feels_c": "apparent_temperature",
             "wind_kmh": "wind_speed_10m", "gusts_kmh": "wind_gusts_10m", "cloud_pct": "cloud_cover",
             "rain_mm": "precipitation", "rain_pct": "precipitation_probability"}
    for col, var in pairs.items():
        if var not in frames[0]:
            continue
        a = frames[0][var].reindex(hour).to_numpy(dtype=float)
        b = frames[1][var].reindex(hour).to_numpy(dtype=float)
        out[col] = a + (b - a) * share


def leg_conditions(points: pd.DataFrame, cond: pd.DataFrame, legs: pd.DataFrame) -> pd.DataFrame:
    """Per leg of plan.legs: sun_pct (share in sun, clear sky), trees_pct, temp range,
    feels_max, wind_max, cloud_pct, rain_pct and a `flag` ("hot and exposed")."""
    d = points["dist_m"].to_numpy() / 1000.0
    rows, prev = [], 0.0
    for at in legs["at_km"]:
        sel = (d >= prev - 1e-9) & (d <= at + 1e-9)
        c = cond[sel]
        day = c["day"].to_numpy(bool)
        row = {"sun_pct": float(c["in_sun"][day].mean() * 100) if day.any() else 0.0,
               "trees_pct": float((c["trees"] >= TREE_SHADE).mean() * 100) if c["trees"].notna().any() else np.nan}
        for col, fn, name in (("temp_c", "min", "temp_min"), ("temp_c", "max", "temp_max"),
                              ("feels_c", "max", "feels_max"), ("wind_kmh", "max", "wind_max"),
                              ("gusts_kmh", "max", "gusts_max"), ("cloud_pct", "mean", "cloud_pct"),
                              ("rain_pct", "max", "rain_pct"), ("rain_mm", "max", "rain_mm_h")):
            v = c[col]
            row[name] = float(getattr(v, fn)()) if v.notna().any() else np.nan
        clear = not (row["cloud_pct"] >= 70)
        row["flag"] = ("hot and exposed" if clear and row["sun_pct"] >= 50
                       and row["feels_max"] >= HOT_FEELS_C else "")
        rows.append(row)
        prev = at
    return pd.DataFrame(rows, index=legs.index)


def summary(cond: pd.DataFrame) -> dict:
    """Route totals: trees_pct, sun_pct (of daylight), land shares, start/finish weather."""
    day = cond["day"].to_numpy(bool)
    land = cond["land"].value_counts(normalize=True)
    out = {"trees_pct": float((cond["trees"] >= TREE_SHADE).mean() * 100) if cond["trees"].notna().any() else None,
           "sun_pct": float(cond["in_sun"][day].mean() * 100) if day.any() else 0.0,
           "dark_pct": float((~day).mean() * 100),
           "land": {k: float(v * 100) for k, v in land.items() if k != "unknown" and v >= 0.02}}
    for end, i in (("start", 0), ("finish", -1)):
        r = cond.iloc[i]
        out[end] = {"time": r["time"].strftime("%H:%M"),
                    **{k: (None if pd.isna(r[k]) else float(r[k]))
                       for k in ("temp_c", "feels_c", "wind_kmh", "cloud_pct", "rain_pct")}}
    return out


def parse_start(text: str, today: date | None = None) -> datetime | None:
    """'2026-12-20 09:00', '2026-12-20' (09:00), 'today 8:30', 'tomorrow', '20/12/2026 9:15'
    -> datetime; None when empty; ValueError when unreadable."""
    import re
    text = (text or "").strip().lower()
    if not text:
        return None
    today = today or date.today()
    m = re.fullmatch(r"(today|tomorrow|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{4})"
                     r"(?:[ t]+(\d{1,2})[:.h](\d{2}))?", text)
    if not m:
        raise ValueError(f"could not read the start {text!r} (write YYYY-MM-DD HH:MM)")
    word = m.group(1)
    if word == "today":
        day = today
    elif word == "tomorrow":
        day = today + timedelta(days=1)
    elif "/" in word:
        d, mo, y = (int(x) for x in word.split("/"))
        day = date(y, mo, d)
    else:
        y, mo, d = (int(x) for x in word.split("-"))
        day = date(y, mo, d)
    hour, minute = (int(m.group(2)), int(m.group(3))) if m.group(2) else (9, 0)
    if not (0 <= hour < 24 and 0 <= minute < 60):
        raise ValueError(f"no such time of day in {text!r}")
    return datetime(day.year, day.month, day.day, hour, minute)
