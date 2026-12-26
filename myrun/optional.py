"""Optional inputs: wellness, plan, race log, Garmin activities.

Each reader returns (frame, state). The frame is None when the input is not configured
("off") or cannot be used ("error"); it is present for "ok", "empty" and "stale". Pages decide
what to show from the state; nothing here raises for a bad file.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from myrun.config import RUN_SPORTS, Config, load_config
from myrun.dates import monday_of, today_ts
from myrun.stravadb import db_mtime

WELLNESS_COLUMNS = ("readiness", "sleep_hours", "hrv_ms", "resting_hr", "body_battery", "stress")
# Detail shown on a card, never a card or a chart of its own.
WELLNESS_DETAIL = ("sleep_score", "deep_sleep_seconds", "rem_sleep_seconds")
GARMIN_NUMERIC = ("ground_contact_ms", "vertical_oscillation_cm", "vertical_ratio_pct",
                  "stride_length_m", "garmin_cadence_spm", "power_w", "aerobic_te",
                  "anaerobic_te", "garmin_load", "vo2max")
GARMIN_COLUMNS = ("garmin_activity_id", "session_name", "session_type", *GARMIN_NUMERIC)
RACE_TEXT = ("name", "place", "type", "garmin_url", "strava_url", "diploma_url")
# Chosen (by Claude): a race-log entry marks the run on its date whose distance is within
# 20 % of the logged one; wider than watch-vs-official course differences (a few percent)
# and than a warm-up added to the recorded activity, narrow enough not to mark a shake-out run.
RACE_MATCH_TOLERANCE = 0.2
NON_RUN_PLAN_TYPES = ("rest", "strength")
SURFACES = ("road", "mixed", "trail")
_WORKOUT_TYPES = {"race": "race", "longRun": "long"}


def none_if_missing(values) -> pd.Series:
    """An object column holding None (never NaN) for missing values."""
    index = values.index if isinstance(values, pd.Series) else None
    return pd.Series([None if pd.isna(v) else v for v in values], index=index, dtype="object")


@dataclass(frozen=True)
class InputState:
    """Health of one input. `stale` means the file is older than `thresholds.stale_hours`;
    `empty` means it read fine but holds nothing for the current period; `error` carries
    the reason in `message`."""
    name: str
    status: str            # off | ok | empty | stale | error
    age_hours: float | None = None
    message: str = ""


def _age_hours(path: Path, now: float | None) -> float:
    return ((now if now is not None else time.time()) - path.stat().st_mtime) / 3600


def _naive(values: pd.Series) -> pd.Series:
    """Drop a timezone, keeping the wall-clock time the file states."""
    return values.dt.tz_localize(None) if values.dt.tz is not None else values


def _off(name: str) -> tuple[None, InputState]:
    return None, InputState(name, "off")


def _error(name: str, message: str) -> tuple[None, InputState]:
    return None, InputState(name, "error", None, message)


def _file_state(name: str, path: Path, cfg: Config, now: float | None) -> InputState:
    age = _age_hours(path, now)
    if age > cfg.stale_hours:
        return InputState(name, "stale", age,
                          f"last updated {age:.0f} hours ago (limit {cfg.stale_hours:.0f})")
    return InputState(name, "ok", age)


def read_wellness(cfg: Config, now: float | None = None):
    """Daily wellness from a Parquet file, one row per day, sorted by date.

    Needs a `date` column and at least one of WELLNESS_COLUMNS. `wellness_columns` in the
    config renames other headers; `sleep_seconds` is converted to `sleep_hours`. Numbers
    become float64. Returns (frame, InputState) like the other readers."""
    name, path = "wellness", cfg.wellness_parquet
    if path is None:
        return _off(name)
    if not path.is_file():
        return _error(name, f"file not found: {path.name}")
    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        return _error(name, f"cannot read {path.name}: {exc}")
    if cfg.wellness_columns:
        absent = [src for src in cfg.wellness_columns.values() if src not in df.columns]
        if absent:
            return _error(name, f"{path.name} lacks mapped column(s): "
                                f"{', '.join(map(repr, absent))}")
        df = pd.DataFrame({field: df[src] for field, src in cfg.wellness_columns.items()})
    if "sleep_seconds" in df.columns and "sleep_hours" not in df.columns:
        df["sleep_hours"] = pd.to_numeric(df["sleep_seconds"], errors="coerce") / 3600
    if "date" not in df.columns:
        return _error(name, f"{path.name} has no 'date' column")
    present = [c for c in WELLNESS_COLUMNS if c in df.columns]
    if not present:
        return _error(name, f"{path.name} has none of the expected columns: "
                            f"{', '.join(WELLNESS_COLUMNS)}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # pandas warns when no format is inferable
        dates = pd.to_datetime(df["date"], errors="coerce")
    df["date"] = _naive(dates).dt.normalize()
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if df.empty:
        return _error(name, f"{path.name} has no rows with a readable date")
    for column in (*present, *(c for c in WELLNESS_DETAIL if c in df.columns)):
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("float64")
    return df, _file_state(name, path, cfg, now)


def read_plan(cfg: Config, today=None):
    """The training plan from a CSV, sorted by date.

    Needs `date`, `session` and `type`. Optional: `distance_km`, `surface` (road, mixed or
    trail; anything else is dropped), `elevation_m`. `type` is lower-cased. The state is
    "empty" when no session falls in the current Monday-to-Sunday week, so a plan that has
    run out is flagged instead of shown as if current."""
    name, path = "plan", cfg.plan_csv
    if path is None:
        return _off(name)
    if not path.is_file():
        return _error(name, f"file not found: {path.name}")
    try:
        df = pd.read_csv(path, dtype=str)
    except Exception as exc:
        return _error(name, f"cannot read {path.name}: {exc}")
    missing = [c for c in ("date", "session", "type") if c not in df.columns]
    if missing:
        return _error(name, f"{path.name} lacks column(s): {', '.join(missing)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["date"])
    if df.empty:
        return _error(name, f"{path.name} has no rows with a readable date")
    df["type"] = df["type"].fillna("").str.strip().str.lower()
    df["session"] = df["session"].fillna("").str.strip()
    distance = df["distance_km"] if "distance_km" in df.columns else pd.Series(pd.NA, df.index)
    df["distance_km"] = pd.to_numeric(distance, errors="coerce").astype("float64")
    climb = df["elevation_m"] if "elevation_m" in df.columns else pd.Series(pd.NA, df.index)
    df["elevation_m"] = pd.to_numeric(climb, errors="coerce").astype("float64")
    if "surface" in df.columns:
        kind = df["surface"].astype("string").str.strip().str.lower()
        df["surface"] = none_if_missing(kind.where(kind.isin(SURFACES), None))
    else:
        df["surface"] = None
    df = df[["date", "session", "type", "distance_km", "surface", "elevation_m"]]
    df = df.sort_values("date").reset_index(drop=True)

    monday = monday_of(today_ts(today))
    in_week = df["date"].between(monday, monday + pd.Timedelta(days=6))
    if not in_week.any():
        return df, InputState(name, "empty", None, "no sessions planned for the current week")
    return df, InputState(name, "ok")


# What the race log (`races.dir`) hands to the rest of the library: the same fields a mapped
# CSV gives, so nothing downstream needs to know which of the two is in use.
_LOG_FIELDS = ["name", "date", "place", "type", "distance_km", "elevation_m", "official_time_s",
               "rank_pct", "garmin_url", "strava_url"]


def _races_from_log(cfg: Config):
    """The races already run, from the race log. Planned races and races not started are
    left out: everything that reads this wants results."""
    from myrun.races import store

    name = "race_log"
    try:
        races = store.table(cfg)
    except Exception as exc:
        return _error(name, f"cannot read the race log: {exc}")
    races = races[races["status"].isin(["done", "dnf"]) & races["date"].notna()
                  & (races["date"] <= pd.Timestamp.now().normalize())].copy()
    for column in ("name", "place", "type", "garmin_url", "strava_url"):
        races[column] = none_if_missing(races[column].astype("string").str.strip())
    return races[_LOG_FIELDS].sort_values("date").reset_index(drop=True), InputState(name, "ok")


def read_races(cfg: Config):
    """The races you ran: from the race log when `races.dir` is set (see myrun.races), else
    from a CSV whose headers you map in `race_log_columns`.

    The result uses the field names (the keys of the mapping), not your headers. `name`
    and `date` are required; dates are parsed with `race_log_date_format`, and rows that do
    not parse are dropped. `rank_pct` may carry a trailing %, `official_time` is H:MM:SS
    and becomes `official_time_s` (seconds)."""
    name, path = "race_log", cfg.race_log_csv
    if cfg.races_dir is not None:
        return _races_from_log(cfg)
    if path is None:
        return _off(name)
    if not path.is_file():
        return _error(name, f"file not found: {path.name}")
    mapping = cfg.race_log_columns
    if "name" not in mapping or "date" not in mapping:
        return _error(name, "race_log_columns must map at least 'name' and 'date'")
    try:
        raw = pd.read_csv(path, dtype=str)
    except Exception as exc:
        return _error(name, f"cannot read {path.name}: {exc}")
    absent = [src for src in mapping.values() if src not in raw.columns]
    if absent:
        return _error(name, f"{path.name} lacks mapped column(s): {', '.join(map(repr, absent))}")

    df = pd.DataFrame({field: raw[src].str.strip() for field, src in mapping.items()})
    df["date"] = pd.to_datetime(df["date"], format=cfg.race_log_date_format, errors="coerce")
    df = df.dropna(subset=["date"])
    if df.empty:
        return _error(name, f"no dates in {path.name} match {cfg.race_log_date_format!r}")
    for column in ("distance_km", "elevation_m"):
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("float64")
    if "rank_pct" in df:
        df["rank_pct"] = pd.to_numeric(df["rank_pct"].str.rstrip("%"), errors="coerce")
    if "official_time" in df:
        df["official_time_s"] = pd.to_timedelta(df.pop("official_time"),
                                                errors="coerce").dt.total_seconds()
    if "type" in df:
        df["type"] = df["type"].str.lower()
    return df.sort_values("date").reset_index(drop=True), InputState(name, "ok")


def read_garmin_activities(cfg: Config, now: float | None = None):
    """Per-activity Garmin data from a CSV or Parquet file, sorted by `start`.

    `start` must be the local wall-clock start time without a timezone, as Strava records
    it; a file with timezone-aware times is rejected, because the join to Strava would be
    off by the UTC offset. Other columns are GARMIN_COLUMNS, all optional."""
    name, path = "garmin_activities", cfg.garmin_activities
    if path is None:
        return _off(name)
    if not path.is_file():
        return _error(name, f"file not found: {path.name}")
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".parquet"):
        return _error(name, f"{path.name} must be a .csv or .parquet file")
    try:
        df = pd.read_csv(path, dtype=str) if suffix == ".csv" else pd.read_parquet(path)
    except Exception as exc:
        return _error(name, f"cannot read {path.name}: {exc}")
    if "start" not in df.columns:
        return _error(name, f"{path.name} has no 'start' column")
    start = pd.to_datetime(df["start"], errors="coerce")
    if start.dt.tz is not None:
        return _error(name, f"'start' in {path.name} carries a timezone; it must be the local "
                            "wall-clock time without one, as Strava records it")
    df["start"] = start.astype("datetime64[ns]")
    for column in (*GARMIN_NUMERIC, "garmin_activity_id"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("float64")
    for column in ("session_name", "session_type"):
        if column in df.columns:
            text = df[column].astype("string").str.strip()
            df[column] = none_if_missing(text.where(text != "", None))
    df = df.dropna(subset=["start"]).sort_values("start").reset_index(drop=True)
    if df.empty:
        return _error(name, f"{path.name} has no rows with a readable start time")
    return df, _file_state(name, path, cfg, now)


def input_states(cfg: Config, today=None, now: float | None = None) -> dict[str, InputState]:
    """State of the database and each optional input, keyed by name. `today` and `now`
    (epoch seconds) exist so tests can fix the clock."""
    try:
        changed = db_mtime(cfg.strava_db).timestamp()
        age = ((now if now is not None else time.time()) - changed) / 3600
        if age > cfg.stale_hours:
            strava = InputState("strava_db", "stale", age,
                                f"the activity database was last updated {age:.0f} hours ago")
        else:
            strava = InputState("strava_db", "ok", age)
    except OSError as exc:
        strava = InputState("strava_db", "error", None, str(exc))
    return {
        "strava_db": strava,
        "wellness": read_wellness(cfg, now)[1],
        "plan": read_plan(cfg, today)[1],
        "race_log": read_races(cfg)[1],
        "garmin_activities": read_garmin_activities(cfg, now)[1],
    }


def input_status(*, cfg: Config | None = None) -> pd.DataFrame:
    """Age and state of every input, as a table."""
    states = input_states(cfg or load_config())
    return pd.DataFrame([asdict(s) for s in states.values()])


def enrich(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Add session_type, race_name and (when available) Garmin columns to activities.

    session_type comes from the first source that has one: Garmin's session type, the plan's
    type for that date (rest and strength rows are ignored), then Strava's own workout
    type (race, long run). Garmin is joined by nearest start time within
    `garmin_join_tolerance_s`, because the two services share no activity id. A race-log
    entry marks the run on its date whose distance is within 20 % of the logged one."""
    df = df.reset_index(drop=True).copy()
    df["session_type"] = None
    df["race_name"] = None
    if df.empty:
        return df
    is_run = df["sport"].isin(RUN_SPORTS)

    garmin, _ = read_garmin_activities(cfg)
    if garmin is not None and len(garmin):
        extra = [c for c in GARMIN_COLUMNS if c in garmin.columns]
        right = garmin[["start", *extra]].rename(columns={"session_type": "_garmin_type"})
        left = df[["activity_id", "start"]].copy()
        left["start"] = left["start"].astype("datetime64[ns]")
        matched = pd.merge_asof(
            left.sort_values("start"), right, on="start", direction="nearest",
            tolerance=pd.Timedelta(seconds=cfg.garmin_join_tolerance_s),
        ).drop(columns="start")
        df = df.merge(matched, on="activity_id", how="left")
        if "_garmin_type" in df:
            garmin_type = df.pop("_garmin_type")
            df["session_type"] = none_if_missing(garmin_type)

    plan, _ = read_plan(cfg)
    if plan is not None:
        by_date = (plan[~plan["type"].isin(NON_RUN_PLAN_TYPES) & (plan["type"] != "")]
                   .drop_duplicates("date").set_index("date")["type"])
        fill = is_run & df["session_type"].isna()
        df.loc[fill, "session_type"] = df.loc[fill, "date"].map(by_date)

    fill = is_run & df["session_type"].isna()
    df.loc[fill, "session_type"] = df.loc[fill, "workout_type"].map(_WORKOUT_TYPES)
    df["session_type"] = none_if_missing(df["session_type"])

    races, _ = read_races(cfg)
    if races is not None and "distance_km" in races:
        for race in races.itertuples(index=False):
            candidates = df[is_run & (df["date"] == race.date)]
            if candidates.empty or pd.isna(race.distance_km):
                continue
            gap = (candidates["distance_km"] - race.distance_km).abs()
            best = gap.idxmin()
            if gap[best] > RACE_MATCH_TOLERANCE * race.distance_km:
                continue
            df.loc[best, "race_name"] = race.name
            df.loc[best, "session_type"] = "race"
            race_type = getattr(race, "type", None)
            if race_type in SURFACES:
                df.loc[best, "surface"] = race_type
    return df
