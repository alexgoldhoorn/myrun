"""Context for the races in the log: the weather on the day, and the time your fitness at
that moment predicted against the time you ran.

Everything but `load_vo2max` is a pure function of frames: `races` is `store.table()`,
`acts` is `activities()`. No network, nothing is written.

The prediction uses only what was known before the race date: Garmin's VO2max estimate put
through the Daniels-Gilbert equations, else Riegel's formula from an earlier road result.
Garmin's VO2max is not the same thing as Daniels' VDOT, so read the difference as a habit
of this watch and runner, not as an exact shortfall.
"""

from __future__ import annotations

import math

import pandas as pd

from myrun import fmt
from myrun.activities import activities
from myrun.config import RUN_SPORTS, Config, load_config

# Chosen values, not a standard: a race is in the hottest class that its temperature or its
# dew point reaches. (lowest temperature in °C, lowest dew point in °C), hottest first.
HOT_TEMP_C, HOT_DEW_C = 24.0, 18.0
WARM_TEMP_C, WARM_DEW_C = 19.0, 15.0
MILD_TEMP_C, MILD_DEW_C = 12.0, 10.0
_HEAT = (("hot", HOT_TEMP_C, HOT_DEW_C), ("warm", WARM_TEMP_C, WARM_DEW_C),
         ("mild", MILD_TEMP_C, MILD_DEW_C))

MIN_DISTANCE_KM = 3.0
MAX_DISTANCE_KM = 42.6          # chosen: a marathon (42.195) with a little course-length slack
VO2MAX_MAX_AGE_DAYS = 60        # chosen: an older estimate says little about race day
RIEGEL_EXPONENT = 1.06          # Riegel, "Athletic records and human endurance", 1981
RIEGEL_MAX_AGE_DAYS = 365
# Chosen: results whose distance is this close (ratio) to the nearest one count as the same
# distance, so that 10.0 and 10.02 km compete on time.
SAME_DISTANCE_RATIO = 1.02

WEATHER_COLUMNS = ("temp_c", "feels_like_c", "humidity_pct", "dew_point_c")
CONDITION_COLUMNS = ("id", *WEATHER_COLUMNS, "heat")
PREDICTION_COLUMNS = ("id", "date", "distance_km", "actual_s", "predicted_s", "diff_s",
                      "diff_pct", "source", "basis")


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# ---- conditions ---------------------------------------------------------------------------

def heat_class(temp_c, dew_point_c) -> str | None:
    """"cool", "mild", "warm" or "hot"; None when both values are missing.

    Chosen thresholds: hot from 24 °C or a dew point of 18 °C, warm from 19 °C or 15 °C,
    mild from 12 °C or 10 °C, cool below that."""
    temp, dew = _number(temp_c), _number(dew_point_c)
    if temp is None and dew is None:
        return None
    for name, min_temp, min_dew in _HEAT:
        if (temp is not None and temp >= min_temp) or (dew is not None and dew >= min_dew):
            return name
    return "cool"


def conditions(races: pd.DataFrame | None, acts: pd.DataFrame | None) -> pd.DataFrame:
    """The weather of each race whose linked activity has a temperature or a dew point.

    Columns: id, temp_c, feels_like_c, humidity_pct, dew_point_c (NaN when missing) and
    heat (see `heat_class`; the thresholds are chosen values)."""
    empty = pd.DataFrame(columns=list(CONDITION_COLUMNS))
    if (races is None or acts is None or races.empty or acts.empty
            or not {"id", "activity_id"} <= set(races.columns) or "activity_id" not in acts.columns):
        return empty
    by_id = {str(a["activity_id"]): a for a in acts.to_dict("records")}
    rows = []
    for race in races.to_dict("records"):
        link = race.get("activity_id")
        activity = None if pd.isna(link) else by_id.get(str(link))
        if activity is None:
            continue
        weather = {c: _number(activity.get(c)) for c in WEATHER_COLUMNS}
        heat = heat_class(weather["temp_c"], weather["dew_point_c"])
        if heat is not None:
            rows.append({"id": race["id"], **weather, "heat": heat})
    if not rows:
        return empty
    out = pd.DataFrame(rows, columns=list(CONDITION_COLUMNS))
    out[list(WEATHER_COLUMNS)] = out[list(WEATHER_COLUMNS)].astype("float64")
    return out


def conditions_text(row) -> str:
    """"18 °C, feels 19, humidity 72 %, warm" for a row of `conditions`; missing parts are
    left out."""
    parts = []
    for column, pattern in (("temp_c", "{:.0f} °C"), ("feels_like_c", "feels {:.0f}"),
                            ("humidity_pct", "humidity {:.0f} %")):
        value = _number(row.get(column))
        if value is not None:
            parts.append(pattern.format(value))
    heat = row.get("heat")
    if isinstance(heat, str) and heat:
        parts.append(heat)
    return ", ".join(parts)


# ---- the Daniels-Gilbert equations --------------------------------------------------------
# J. Daniels and J. Gilbert, "Oxygen Power: Performance Tables for Distance Runners", 1979.
# v is the velocity in m/min, t the duration in minutes, VO2 in ml/kg/min.
#   VO2(v)  = -4.60 + 0.182258 v + 0.000104 v^2
#   %max(t) = 0.8 + 0.1894393 e^(-0.012778 t) + 0.2989558 e^(-0.1932605 t)
#   VDOT    = VO2(v) / %max(t)

def _vo2_at(velocity: float) -> float:
    return -4.60 + 0.182258 * velocity + 0.000104 * velocity ** 2


def _fraction_of_max(minutes: float) -> float:
    return (0.8 + 0.1894393 * math.exp(-0.012778 * minutes)
            + 0.2989558 * math.exp(-0.1932605 * minutes))


def vdot_time_s(vo2max, distance_km) -> float | None:
    """The race time in seconds for a VO2max over a distance, or None when either is
    missing or the time falls outside 1 minute to 24 hours."""
    value, distance = _number(vo2max), _number(distance_km)
    if value is None or distance is None or value <= 0 or distance <= 0:
        return None

    def surplus(minutes: float) -> float:       # falls as the time gets longer
        return _vo2_at(distance * 1000 / minutes) - value * _fraction_of_max(minutes)

    low, high = 1.0, 24 * 60.0
    if surplus(low) < 0 or surplus(high) > 0:
        return None
    for _ in range(60):
        middle = (low + high) / 2
        if surplus(middle) > 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2 * 60


# ---- predicted against actual -------------------------------------------------------------

def vo2max_of(acts: pd.DataFrame | None) -> pd.Series:
    """Garmin's VO2max estimate on runs by date (the day's last value), from an activities
    frame. An empty series when the frame has no such column."""
    empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([]), name="vo2max")
    if acts is None or not {"vo2max", "sport", "start", "date"} <= set(acts.columns):
        return empty
    runs = acts[acts["sport"].isin(RUN_SPORTS)].dropna(subset=["vo2max"]).sort_values("start")
    if runs.empty:
        return empty
    return runs.groupby("date")["vo2max"].last().astype("float64")


def load_vo2max(cfg: Config | None = None) -> pd.Series:
    """`vo2max_of` the activities in the database. An empty series when the Garmin input, or
    the database, is missing."""
    try:
        return vo2max_of(activities(RUN_SPORTS, cfg=cfg or load_config()))
    except Exception:       # no config or database: there is simply no estimate
        return vo2max_of(None)


def _vo2max_series(vo2max) -> pd.Series:
    """A date -> value series, sorted, from a series indexed by date or a frame with `date`
    and `vo2max` (or `value`) columns."""
    empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
    if vo2max is None or len(vo2max) == 0:
        return empty
    if isinstance(vo2max, pd.DataFrame):
        column = next((c for c in ("vo2max", "value") if c in vo2max.columns), None)
        if column is None or "date" not in vo2max.columns:
            return empty
        vo2max = vo2max.set_index("date")[column]
    values = pd.to_numeric(vo2max, errors="coerce")
    values.index = pd.to_datetime(values.index, errors="coerce")
    values = values[values.index.notna() & (values > 0)]
    return values.sort_index(kind="stable")


def _road_results(races: pd.DataFrame | None) -> pd.DataFrame:
    """The finished road races with an official time between 3 km and the marathon."""
    needed = ["id", "date", "status", "type", "distance_km", "official_time_s"]
    if races is None or races.empty or not set(needed) <= set(races.columns):
        return pd.DataFrame(columns=needed)
    out = races[needed].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    for column in ("distance_km", "official_time_s"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    keep = ((out["status"] == "done") & (out["type"] == "road") & out["date"].notna()
            & out["distance_km"].between(MIN_DISTANCE_KM, MAX_DISTANCE_KM)
            & (out["official_time_s"] > 0))
    return out[keep].sort_values(["date", "id"])


def _from_vo2max(vo2max: pd.Series, date: pd.Timestamp, distance_km: float):
    before = vo2max[(vo2max.index < date)
                    & (vo2max.index >= date - pd.Timedelta(days=VO2MAX_MAX_AGE_DAYS))]
    if before.empty:
        return None
    value = float(before.iloc[-1])
    seconds = vdot_time_s(value, distance_km)
    if seconds is None:
        return None
    return seconds, "vo2max", f"VO2max {value:g} on {before.index[-1]:%Y-%m-%d}"


def best_basis(results: pd.DataFrame, date: pd.Timestamp, distance_km: float,
               max_age_days: int = RIEGEL_MAX_AGE_DAYS):
    """(seconds over `distance_km`, the result they come from) for the best road result of the
    `max_age_days` before `date` at the nearest distance, scaled by Riegel's formula; None without one."""
    earlier = results[(results["date"] < date)
                      & (results["date"] >= date - pd.Timedelta(days=max_age_days))]
    if earlier.empty:
        return None
    ratio = earlier["distance_km"] / distance_km
    ratio = ratio.where(ratio >= 1, 1 / ratio)
    near = earlier[ratio <= ratio.min() * SAME_DISTANCE_RATIO]
    times = near["official_time_s"] * (distance_km / near["distance_km"]) ** RIEGEL_EXPONENT
    return float(times.min()), near.loc[times.idxmin()]


def _from_riegel(results: pd.DataFrame, date: pd.Timestamp, distance_km: float):
    found = best_basis(results, date, distance_km)
    if found is None:
        return None
    seconds, best = found
    basis = f"Riegel from {best['distance_km']:g} km {fmt.duration(best['official_time_s'])}"
    return seconds, "riegel", basis


def predictions(races: pd.DataFrame | None, vo2max=None) -> pd.DataFrame:
    """For each finished road race (3 km to marathon) with an official time, what was
    predicted before race day. Races with nothing to predict from are left out.

    `vo2max` is a series indexed by date, or a frame with `date` and `vo2max`/`value`
    (see `load_vo2max`). The newest value from the 60 days before the race is used; without
    one, the best road result of the 365 days before at the closest distance.

    Columns: id, date, distance_km, actual_s, predicted_s, diff_s (actual minus predicted,
    positive is slower), diff_pct (diff_s as % of predicted), source ("vo2max" or
    "riegel"), basis."""
    results = _road_results(races)
    estimates = _vo2max_series(vo2max)
    rows = []
    for race in results.itertuples(index=False):
        found = (_from_vo2max(estimates, race.date, race.distance_km)
                 or _from_riegel(results, race.date, race.distance_km))
        if found is None:
            continue
        predicted, source, basis = found
        diff = race.official_time_s - predicted
        rows.append({"id": race.id, "date": race.date, "distance_km": float(race.distance_km),
                     "actual_s": float(race.official_time_s), "predicted_s": predicted,
                     "diff_s": diff, "diff_pct": diff / predicted * 100,
                     "source": source, "basis": basis})
    return pd.DataFrame(rows, columns=list(PREDICTION_COLUMNS))


def summary(predictions: pd.DataFrame | None) -> dict:
    """{"n", "median_diff_pct" (positive: slower than predicted), "share_faster" (0 to 1)};
    the last two are None without predictions."""
    if predictions is None or predictions.empty or "diff_pct" not in predictions.columns:
        return {"n": 0, "median_diff_pct": None, "share_faster": None}
    diff = predictions["diff_pct"].dropna()
    if diff.empty:
        return {"n": 0, "median_diff_pct": None, "share_faster": None}
    return {"n": int(len(diff)), "median_diff_pct": float(diff.median()),
            "share_faster": float((diff < 0).mean())}


def prediction_text(row) -> str:
    """"predicted 41:21 (VO2max 50 on 2024-03-01), ran 42:10: 2.0 % slower" for a row of
    `predictions`; "" when the row lacks a time."""
    predicted, actual = _number(row.get("predicted_s")), _number(row.get("actual_s"))
    if not predicted or actual is None:
        return ""
    pct = (actual - predicted) / predicted * 100
    verdict = "as predicted" if round(abs(pct), 1) == 0 else (
        f"{abs(pct):.1f} % {'slower' if pct > 0 else 'faster'}")
    basis = row.get("basis")
    basis = f" ({basis})" if isinstance(basis, str) and basis else ""
    return f"predicted {fmt.duration(predicted)}{basis}, ran {fmt.duration(actual)}: {verdict}"
