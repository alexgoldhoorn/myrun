"""Configuration: one YAML file kept outside the repo.

`load_config()` reads the file named by its argument, else `$MYRUN_CONFIG`, else
`~/.config/myrun/config.yaml`. Every library function takes an optional `cfg=` and loads
the default config when it is None. See `config.example.yaml` for every key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

DEFAULT_CONFIG = "~/.config/myrun/config.yaml"
RUN_SPORTS = ("Run", "TrailRun")


class ConfigError(Exception):
    """The config file is missing, unreadable or has an unknown or invalid key."""


@dataclass(frozen=True)
class Config:
    """The parsed config file. Field names differ a little from the YAML keys
    (`sfs_url` is `links.statistics_for_strava_url`, `hr_*` are under `hr:`,
    `device_owned_from` is `devices:`); `load_config()` does the mapping.

    Paths are expanded (`~`) but not checked: a missing input file shows up as an
    "error" state in `input_status()`, not as an exception here."""
    strava_db: Path
    cache_dir: Path = Path(os.path.expanduser("~/.cache/myrun"))
    wellness_parquet: Path | None = None
    plan_csv: Path | None = None
    race_log_csv: Path | None = None
    garmin_activities: Path | None = None
    race_log_columns: dict[str, str] = field(default_factory=dict)
    race_log_date_format: str = "%d/%m/%Y"
    wellness_columns: dict[str, str] = field(default_factory=dict)
    sfs_url: str | None = None
    dashboard_url: str | None = None                    # links.dashboard_url: this dashboard, for links in chat
    max_hr: int | None = None                           # None: observed from recent runs
    hr_zone_upper_bounds: tuple[int, ...] | None = None  # None: calculated from max_hr
    easy_hr_band: tuple[int, int] | None = None          # None: calculated from max_hr
    hr_sensors: tuple[tuple[date, str], ...] = ()        # (in use from, name), oldest first
    hr_sensors_worn: str = "all"                        # "hard": only on hard runs, the rest is wrist HR
    mixed_hilliness_m_per_km: float | None = None        # None: surface is the sport type only
    efficiency_max_hilliness_m_per_km: float = 20.0
    grade_class_m_per_km: float = 20.0
    load_bands: tuple[float, float, float] = (0.8, 1.3, 1.5)
    stale_hours: float = 36.0
    garmin_join_tolerance_s: int = 120
    device_owned_from: dict[str, date] = field(default_factory=dict)  # device -> first day it was yours
    valhalla_url: str | None = None                     # route analyzer: None = http://127.0.0.1:8002
    osm_way_tags: Path | None = None                    # None = <cache_dir>/osm/way_tags.parquet
    surface_rules: Path | None = None                   # None = the packaged surface_rules.yaml
    route_inbox: Path | None = None                     # drop folder for GPX files (None = none)
    route_inbox_label: str | None = None                # how the dashboard names that folder
    races_dir: Path | None = None                       # races.dir: the race log (None = off)
    pacepro: bool = False                               # races.pacepro: a job of yours sends PacePro requests


_TOP = {"strava_db", "cache_dir", "inputs", "race_log_columns", "race_log_date_format", "wellness_columns", "links",
        "hr", "thresholds", "devices", "routes", "races"}
_INPUTS = {"wellness_parquet", "plan_csv", "race_log_csv", "garmin_activities"}
_OLD_INPUTS = {"garmin_activities_parquet": "garmin_activities"}   # still accepted
_LINKS = {"statistics_for_strava_url", "dashboard_url"}
_ROUTES = {"valhalla_url", "osm_way_tags", "surface_rules", "inbox_dir", "inbox_label"}
_RACES = {"dir", "pacepro"}
_HR = {"max_hr", "zone_upper_bounds", "easy_band", "sensors", "sensors_worn"}
_THRESHOLDS = {"mixed_hilliness_m_per_km", "efficiency_max_hilliness_m_per_km",
               "grade_class_m_per_km", "load_bands", "stale_hours", "garmin_join_tolerance_s"}

WELLNESS_FIELDS = ("date", "readiness", "sleep_hours", "sleep_seconds", "hrv_ms", "resting_hr",
                   "body_battery", "stress", "sleep_score", "deep_sleep_seconds",
                   "rem_sleep_seconds", "hrv_status")


def _path(value) -> Path | None:
    return Path(os.path.expanduser(str(value))) if value else None


def _section(raw: dict, name: str, allowed: set[str], source: Path) -> dict:
    section = raw.get(name) or {}
    if not isinstance(section, dict):
        raise ConfigError(f"{source}: '{name}' must be a mapping")
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ConfigError(f"{source}: unknown key(s) in '{name}': {', '.join(unknown)}")
    return section


def _numbers(value, count: int, what: str, source: Path, *, kind=float,
             ascending: bool = False) -> tuple:
    """A list of exactly `count` positive numbers (optionally strictly rising), else ConfigError."""
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ConfigError(f"{source}: '{what}' must be a list of {count} numbers")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or item <= 0:
            raise ConfigError(f"{source}: '{what}' must hold positive numbers, got {item!r}")
        out.append(kind(item))
    if ascending and any(b <= a for a, b in zip(out, out[1:])):
        raise ConfigError(f"{source}: '{what}' must be strictly increasing")
    return tuple(out)


def _number(value, what: str, source: Path, *, kind=float) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{source}: '{what}' must be a number, got {value!r}")
    return kind(value)


def _sensors(items, source: Path) -> tuple[tuple[date, str], ...]:
    out = []
    for item in items if isinstance(items, list) else [items]:
        since = item.get("since") if isinstance(item, dict) else None
        if not isinstance(since, date) or not item.get("name"):
            raise ConfigError(f"{source}: each 'hr.sensors' entry needs since: YYYY-MM-DD and name")
        out.append((since, str(item["name"])))
    return tuple(sorted(out))


def _devices(items, source: Path) -> dict[str, date]:
    """Watches bought second hand: activities recorded on them before `owned_from` belong
    to the previous owner (they sync into the account when the watch is first paired)."""
    out = {}
    for item in items if isinstance(items, list) else [items]:
        owned = item.get("owned_from") if isinstance(item, dict) else None
        if not isinstance(owned, date) or not item.get("name"):
            raise ConfigError(f"{source}: each 'devices' entry needs name and owned_from: YYYY-MM-DD")
        out[str(item["name"])] = owned
    return out


def load_config(path: str | Path | None = None) -> Config:
    """Read and validate the config file. Raises ConfigError for a missing file, an unknown
    key (a typo must not be silently ignored), or a value of the wrong shape."""
    source = Path(os.path.expanduser(str(path or os.environ.get("MYRUN_CONFIG") or DEFAULT_CONFIG)))
    if not source.is_file():
        raise ConfigError(f"config file not found: {source}")
    raw = yaml.safe_load(source.read_text()) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{source}: the file must contain a mapping")
    unknown = sorted(set(raw) - _TOP)
    if unknown:
        raise ConfigError(f"{source}: unknown key(s): {', '.join(unknown)}")
    if not raw.get("strava_db"):
        raise ConfigError(f"{source}: 'strava_db' is required")

    inputs = _section(raw, "inputs", _INPUTS | set(_OLD_INPUTS), source)
    links = _section(raw, "links", _LINKS, source)
    routes = _section(raw, "routes", _ROUTES, source)
    races = _section(raw, "races", _RACES, source)
    hr = _section(raw, "hr", _HR, source)
    thresholds = _section(raw, "thresholds", _THRESHOLDS, source)

    kwargs: dict = {"strava_db": _path(raw["strava_db"])}
    if raw.get("cache_dir"):
        kwargs["cache_dir"] = _path(raw["cache_dir"])
    for old, new in _OLD_INPUTS.items():
        if inputs.get(old):
            if inputs.get(new):
                raise ConfigError(f"{source}: set '{new}' or '{old}' in 'inputs', not both")
            inputs = {**inputs, new: inputs[old]}
    for key in _INPUTS:
        kwargs[key] = _path(inputs.get(key))
    if raw.get("race_log_columns"):
        kwargs["race_log_columns"] = dict(raw["race_log_columns"])
    if raw.get("race_log_date_format"):
        kwargs["race_log_date_format"] = str(raw["race_log_date_format"])
    if raw.get("wellness_columns"):
        mapping = dict(raw["wellness_columns"])
        unknown = sorted(set(mapping) - set(WELLNESS_FIELDS))
        if unknown:
            raise ConfigError(f"{source}: unknown field(s) in 'wellness_columns': "
                              f"{', '.join(unknown)}; allowed: {', '.join(WELLNESS_FIELDS)}")
        kwargs["wellness_columns"] = mapping
    if links.get("dashboard_url"):
        kwargs["dashboard_url"] = str(links["dashboard_url"]).rstrip("/")
    if links.get("statistics_for_strava_url"):
        kwargs["sfs_url"] = str(links["statistics_for_strava_url"]).rstrip("/")
    if hr.get("max_hr"):
        kwargs["max_hr"] = _number(hr["max_hr"], "hr.max_hr", source, kind=int)
    if hr.get("zone_upper_bounds"):
        kwargs["hr_zone_upper_bounds"] = _numbers(hr["zone_upper_bounds"], 4, "hr.zone_upper_bounds",
                                                  source, kind=int, ascending=True)
    if hr.get("easy_band"):
        kwargs["easy_hr_band"] = _numbers(hr["easy_band"], 2, "hr.easy_band", source,
                                          kind=int, ascending=True)
    if hr.get("sensors"):
        kwargs["hr_sensors"] = _sensors(hr["sensors"], source)
    if hr.get("sensors_worn"):
        if hr["sensors_worn"] not in ("all", "hard"):
            raise ConfigError(f"{source}: 'hr.sensors_worn' must be 'all' or 'hard'")
        kwargs["hr_sensors_worn"] = hr["sensors_worn"]
    for key in _THRESHOLDS - {"load_bands", "garmin_join_tolerance_s"}:
        if thresholds.get(key) is not None:
            kwargs[key] = _number(thresholds[key], f"thresholds.{key}", source)
    if "load_bands" in thresholds:
        kwargs["load_bands"] = _numbers(thresholds["load_bands"], 3, "thresholds.load_bands",
                                        source, ascending=True)
    if "garmin_join_tolerance_s" in thresholds:
        kwargs["garmin_join_tolerance_s"] = _number(thresholds["garmin_join_tolerance_s"],
                                                    "thresholds.garmin_join_tolerance_s", source, kind=int)
    if raw.get("devices"):
        kwargs["device_owned_from"] = _devices(raw["devices"], source)
    if routes.get("valhalla_url"):
        kwargs["valhalla_url"] = str(routes["valhalla_url"]).rstrip("/")
    for key in ("osm_way_tags", "surface_rules"):
        if routes.get(key):
            kwargs[key] = _path(routes[key])
    if routes.get("inbox_dir"):
        kwargs["route_inbox"] = _path(routes["inbox_dir"])
    if routes.get("inbox_label"):
        kwargs["route_inbox_label"] = str(routes["inbox_label"])
    if races.get("dir"):
        kwargs["races_dir"] = _path(races["dir"])
    if races.get("pacepro") is not None:
        if not isinstance(races["pacepro"], bool):
            raise ConfigError(f"{source}: 'races.pacepro' must be true or false")
        kwargs["pacepro"] = races["pacepro"]
    return Config(**kwargs)
