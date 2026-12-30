"""The race log's storage: `<races.dir>/races.db` and `<races.dir>/diplomas/`.

One row per race, planned or run. Values you typed are never replaced by an automatic
fill: `update(..., only_empty=True)` writes only fields that are still empty, and every
field remembers where its value came from (`sources`: manual, watch, mail, web, diploma,
plan, import).

The database uses SQLite's rollback journal, not WAL: every commit then changes the
file's modification time, which is what the dashboard's cache watches.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from myrun.config import Config, load_config

DB_NAME = "races.db"
DIPLOMAS = "diplomas"
STATUSES = ("planned", "done", "dnf", "dns")     # dnf: did not finish, dns: did not start
TYPES = ("road", "trail", "mixed")
MAX_DIPLOMA_BYTES = 20 * 1024 * 1024             # chosen: a scanned diploma is a few MB
DIPLOMA_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg")

# field -> (kind, label). The order is the order of the export and of the forms.
FIELDS: dict[str, tuple[str, str]] = {
    "name": ("text", "Name"),
    "date": ("date", "Date"),
    "status": ("status", "Status"),
    "place": ("text", "Place"),
    "type": ("type", "Type"),
    "web": ("url", "Web"),
    "start_time": ("clock", "Start"),
    "distance_km": ("number", "Distance (km)"),
    "elevation_m": ("number", "Climb (m)"),
    "official_time_s": ("duration", "Official time"),       # net (chip) time
    "gun_time_s": ("duration", "Gun time"),                 # from the start signal
    "splits": ("text", "Splits"),                           # "5k 0:22:47, 10k 0:46:34"
    "watch_time_s": ("duration", "Watch time"),
    "watch_distance_km": ("number", "Watch distance (km)"),
    "watch_elevation_m": ("number", "Watch climb (m)"),
    "rank_all": ("int", "Rank"),
    "total_all": ("int", "Finishers"),
    "rank_gender": ("int", "Rank (gender)"),
    "total_gender": ("int", "Finishers (gender)"),
    "category": ("text", "Category"),
    "rank_category": ("int", "Rank (category)"),
    "total_category": ("int", "Finishers (category)"),
    "bib": ("text", "Bib"),
    "diploma": ("text", "Diploma"),
    "activity_id": ("text", "Activity"),
    "garmin_url": ("url", "Garmin"),
    "strava_url": ("url", "Strava"),
    "note": ("text", "Note"),
}
# Rank as a share of the finishers, computed on reading: (percentage field, rank, total).
PERCENTAGES = (("rank_pct", "rank_all", "total_all"),
               ("rank_gender_pct", "rank_gender", "total_gender"),
               ("rank_category_pct", "rank_category", "total_category"))
PCT_LABELS = {"rank_pct": "Rank %", "rank_gender_pct": "Rank % (gender)",
              "rank_category_pct": "Rank % (category)"}

_SQL_TYPES = {"number": "REAL", "duration": "REAL", "int": "INTEGER"}
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS races (id INTEGER PRIMARY KEY AUTOINCREMENT, "
    + ", ".join(f"{name} {_SQL_TYPES.get(kind, 'TEXT')}" for name, (kind, _) in FIELDS.items())
    + ", sources TEXT NOT NULL DEFAULT '{}', created_at TEXT, updated_at TEXT)"
)
# The plan of a race (goals, paces per part) as JSON, see planner.py. A table of its own: it is
# one document, not a field to fill, import or export.
_PLANS = ("CREATE TABLE IF NOT EXISTS race_plans (race_id INTEGER PRIMARY KEY, "
          "plan TEXT NOT NULL, updated_at TEXT)")


class RaceLogError(Exception):
    """The race log is not configured, a race was not found, or a value does not parse."""


def races_dir(cfg: Config | None = None) -> Path | None:
    return (cfg or load_config()).races_dir


def enabled(cfg: Config) -> bool:
    return cfg.races_dir is not None


def _require_dir(cfg: Config) -> Path:
    if cfg.races_dir is None:
        raise RaceLogError("the race log is off: set races.dir in the config")
    return Path(cfg.races_dir)


def db_path(cfg: Config) -> Path:
    return _require_dir(cfg) / DB_NAME


def connect(cfg: Config) -> sqlite3.Connection:
    """Open the race log, creating the folder and the table on first use."""
    folder = _require_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(folder / DB_NAME, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute(_SCHEMA)
    conn.execute(_PLANS)
    have = {r[1] for r in conn.execute("PRAGMA table_info(races)")}
    for name, (kind, _) in FIELDS.items():       # a field added in a later version
        if name not in have:
            conn.execute(f"ALTER TABLE races ADD COLUMN {name} {_SQL_TYPES.get(kind, 'TEXT')}")
    return conn


# ---- values -------------------------------------------------------------------------------

def parse_duration(text) -> float | None:
    """'42:41', '0:42:41', '1:53:54', '1h53m54s' or seconds -> seconds."""
    if text is None or isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return float(text) if text == text and text > 0 else None
    raw = str(text).strip().lower()
    if not raw:
        return None
    if re.fullmatch(r"\d+(\.\d+)?", raw):
        return float(raw) or None
    match = re.fullmatch(r"(?:(\d+)\s*h)?\s*(?:(\d+)\s*m(?:in)?)?\s*(?:(\d+)\s*s)?", raw)
    if match and any(match.groups()):
        hours, minutes, seconds = (int(g or 0) for g in match.groups())
        return float(hours * 3600 + minutes * 60 + seconds) or None
    parts = raw.split(":")
    if len(parts) not in (2, 3) or not all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts):
        raise RaceLogError(f"not a time: {text!r} (use h:mm:ss or mm:ss)")
    numbers = [float(p) for p in parts]
    if any(n >= 60 for n in numbers[1:]):
        raise RaceLogError(f"not a time: {text!r} (minutes and seconds go up to 59)")
    total = 0.0
    for n in numbers:
        total = total * 60 + n
    return total or None


def parse_date(text, date_format: str | None = None) -> str:
    """A date as ISO text. Accepts ISO, the given strftime format, or day/month/year."""
    if isinstance(text, (date, datetime, pd.Timestamp)):
        return pd.Timestamp(text).date().isoformat()
    raw = str(text or "").strip()
    for fmt in (date_format, "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        if not fmt:
            continue
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    raise RaceLogError(f"not a date: {text!r} (use YYYY-MM-DD)")


def clean_value(field: str, value, date_format: str | None = None):
    """A typed or imported value as the store keeps it; None for an empty one."""
    if field not in FIELDS:
        raise RaceLogError(f"unknown field {field!r}; known: {', '.join(FIELDS)}")
    kind = FIELDS[field][0]
    if value is None or (isinstance(value, float) and value != value):
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    if kind == "date":
        return parse_date(value, date_format)
    if kind == "duration":
        return parse_duration(value)
    if kind in ("number", "int"):
        try:
            number = float(str(value).replace(",", ".").rstrip("%"))
        except ValueError:
            raise RaceLogError(f"{field}: not a number: {value!r}") from None
        if number < 0:
            raise RaceLogError(f"{field}: must not be negative")
        return int(round(number)) if kind == "int" else number
    text = str(value)
    if kind == "status":
        text = text.lower()
        if text not in STATUSES:
            raise RaceLogError(f"status must be one of {', '.join(STATUSES)}")
    elif kind == "type":
        text = text.lower()
        if text not in TYPES:
            raise RaceLogError(f"type must be one of {', '.join(TYPES)}")
    elif kind == "clock":
        match = re.fullmatch(r"(\d{1,2})[:.h](\d{2})(?::\d{2})?", text)
        if not match or int(match.group(1)) > 23 or int(match.group(2)) > 59:
            raise RaceLogError(f"{field}: not a time of day: {value!r} (use HH:MM)")
        text = f"{int(match.group(1)):02d}:{match.group(2)}"
    elif kind == "url":
        if not re.match(r"https?://", text, re.IGNORECASE):
            raise RaceLogError(f"{field}: a link must start with http:// or https://")
    return text


def _clean(values: dict, date_format: str | None = None) -> dict:
    return {field: clean_value(field, value, date_format) for field, value in values.items()}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---- reading ------------------------------------------------------------------------------

def table(cfg: Config | None = None) -> pd.DataFrame:
    """Every race, oldest first: `id`, the FIELDS, the rank percentages and `sources` (a
    dict per row). `date` is a Timestamp. An empty frame with the same columns when the
    log has no races yet."""
    cfg = cfg or load_config()
    with closing(connect(cfg)) as conn:
        df = pd.read_sql_query("SELECT * FROM races ORDER BY date, id", conn)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for name, (kind, _) in FIELDS.items():
        if kind in ("number", "duration", "int"):
            df[name] = pd.to_numeric(df[name], errors="coerce").astype("float64")
    for pct, rank, total in PERCENTAGES:
        df[pct] = (df[rank] / df[total] * 100).where(df[total] > 0).round(2)
    df["sources"] = [json.loads(s) if s else {} for s in df["sources"]]
    return df.reset_index(drop=True)


def get(cfg: Config, race_id: int) -> dict:
    with closing(connect(cfg)) as conn:
        row = conn.execute("SELECT * FROM races WHERE id = ?", (int(race_id),)).fetchone()
    if row is None:
        raise RaceLogError(f"no race with id {race_id}")
    out = dict(row)
    out["sources"] = json.loads(out["sources"] or "{}")
    return out


def find(cfg: Config, ref: str) -> dict:
    """One race by id, by date (YYYY-MM-DD) or by part of its name, optionally followed by
    a year ("merce 2026"). With several matches the newest wins only when the name is
    exact; otherwise the error lists them."""
    ref = str(ref or "").strip()
    if not ref:
        raise RaceLogError("give a race: its id, date or (part of) its name")
    if re.fullmatch(r"\d{1,6}", ref) and not re.fullmatch(r"(19|20)\d\d", ref):
        return get(cfg, int(ref))
    races = table(cfg)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", ref):
        hits = races[races["date"] == pd.Timestamp(ref)]
    else:
        year = None
        match = re.search(r"\b((?:19|20)\d\d)\s*$", ref)
        words = ref
        if match:
            year, words = int(match.group(1)), ref[:match.start()].strip()
        names = races["name"].fillna("").map(_fold)
        hits = races[names.map(lambda n: all(w in n for w in _fold(words).split()))] if words else races
        if year is not None:
            hits = hits[hits["date"].dt.year == year]
    if hits.empty:
        raise RaceLogError(f"no race matches {ref!r}")
    if len(hits) > 1:
        exact = hits[hits["name"].fillna("").map(_fold) == _fold(ref)]
        if len(exact) == 1:
            hits = exact
        else:
            listed = "; ".join(f"{int(r.id)}: {r.date:%Y-%m-%d} {r.name}"
                               for r in hits.sort_values("date", ascending=False).head(8).itertuples())
            raise RaceLogError(f"{len(hits)} races match {ref!r}, use an id: {listed}")
    return get(cfg, int(hits.iloc[0]["id"]))


def _fold(text: str) -> str:
    """Lower case without accents or punctuation, for matching names."""
    import unicodedata
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", plain.lower()).strip()


def is_empty(value) -> bool:
    return value is None or value == "" or (isinstance(value, float) and value != value)


# ---- writing ------------------------------------------------------------------------------

def add(cfg: Config, values: dict, source: str = "manual", date_format: str | None = None) -> int:
    """Add a race; `name` and `date` are required. Status defaults to planned for a date
    ahead and done otherwise. Returns the new id."""
    values = {k: v for k, v in _clean(values, date_format).items() if v is not None}
    if not values.get("name") or not values.get("date"):
        raise RaceLogError("a race needs at least a name and a date")
    values.setdefault("status", "planned" if values["date"] > date.today().isoformat() else "done")
    sources = {field: source for field in values if field not in ("name", "date", "status")}
    columns = list(values)
    now = _now()
    with closing(connect(cfg)) as conn, conn:
        cursor = conn.execute(
            f"INSERT INTO races ({', '.join(columns)}, sources, created_at, updated_at) "
            f"VALUES ({', '.join('?' * len(columns))}, ?, ?, ?)",
            [*values.values(), json.dumps(sources), now, now])
        return int(cursor.lastrowid)


def update(cfg: Config, race_id: int, values: dict, source: str = "manual",
           only_empty: bool = False, date_format: str | None = None) -> dict:
    """Change fields of one race. With `only_empty`, fields that already hold a value are
    left alone (an automatic fill never replaces what is there). Returns {field: new value}
    for the fields that changed."""
    values = _clean(values, date_format)
    current = get(cfg, race_id)
    changed = {}
    for field, value in values.items():
        old = current.get(field)
        if only_empty and not is_empty(old):
            continue
        if value == old or (is_empty(value) and is_empty(old)):
            continue
        if field in ("name", "date") and is_empty(value):
            raise RaceLogError(f"{field} cannot be empty")
        changed[field] = value
    if not changed:
        return {}
    sources = current["sources"]
    for field, value in changed.items():
        if is_empty(value):
            sources.pop(field, None)
        else:
            sources[field] = source
    with closing(connect(cfg)) as conn, conn:
        conn.execute(
            f"UPDATE races SET {', '.join(f'{f} = ?' for f in changed)}, sources = ?, updated_at = ? "
            "WHERE id = ?", [*changed.values(), json.dumps(sources), _now(), int(race_id)])
    return changed


def delete(cfg: Config, race_id: int) -> dict:
    """Remove a race and its plan (its diploma file stays in the folder). Returns the
    removed row."""
    row = get(cfg, race_id)
    with closing(connect(cfg)) as conn, conn:
        conn.execute("DELETE FROM race_plans WHERE race_id = ?", (int(race_id),))
        conn.execute("DELETE FROM races WHERE id = ?", (int(race_id),))
    return row


# ---- plans --------------------------------------------------------------------------------

def plan(cfg: Config, race_id: int) -> dict | None:
    """The saved plan of a race, or None."""
    with closing(connect(cfg)) as conn:
        row = conn.execute("SELECT plan FROM race_plans WHERE race_id = ?",
                           (int(race_id),)).fetchone()
    return json.loads(row["plan"]) if row else None


def save_plan(cfg: Config, race_id: int, values: dict) -> None:
    get(cfg, race_id)                              # a plan belongs to a race in the log
    with closing(connect(cfg)) as conn, conn:
        conn.execute("INSERT INTO race_plans (race_id, plan, updated_at) VALUES (?, ?, ?) "
                     "ON CONFLICT (race_id) DO UPDATE SET plan = excluded.plan, "
                     "updated_at = excluded.updated_at",
                     (int(race_id), json.dumps(values, ensure_ascii=False), _now()))


# ---- diplomas -----------------------------------------------------------------------------

def diplomas_dir(cfg: Config) -> Path:
    return _require_dir(cfg) / DIPLOMAS


def diploma_path(cfg: Config, race: dict) -> Path | None:
    """The diploma file of a race, or None when it has none or the file is gone."""
    name = race.get("diploma")
    if is_empty(name):
        return None
    path = diplomas_dir(cfg) / Path(str(name)).name
    return path if path.is_file() else None


def _safe_name(name: str) -> str:
    stem, suffix = Path(name).stem, Path(name).suffix.lower()
    stem = re.sub(r"[^\w .,'()+-]+", " ", stem, flags=re.UNICODE).strip(" .") or "diploma"
    return f"{stem[:120]}{suffix}"


def attach_diploma(cfg: Config, race_id: int, *, path: Path | None = None,
                   data: bytes | None = None, filename: str | None = None,
                   source: str = "manual", replace: bool = True) -> str:
    """Store a diploma (a PDF or an image) in the diplomas folder and link it to the race.

    Give a file `path`, or `data` with a `filename`. A file already in the folder is linked
    without copying. Returns the stored file name."""
    race = get(cfg, race_id)
    if not replace and diploma_path(cfg, race) is not None:
        return race["diploma"]
    if path is not None:
        path = Path(path).expanduser()
        if not path.is_file():
            raise RaceLogError(f"file not found: {path}")
        filename = filename or path.name
        size = path.stat().st_size
    elif data is not None and filename:
        size = len(data)
    else:
        raise RaceLogError("give a file path, or data with a file name")
    if Path(filename).suffix.lower() not in DIPLOMA_SUFFIXES:
        raise RaceLogError(f"a diploma must be one of {', '.join(DIPLOMA_SUFFIXES)}")
    if not 0 < size <= MAX_DIPLOMA_BYTES:
        raise RaceLogError("the diploma file is empty or larger than 20 MB")
    head = data[:5] if data is not None else path.open("rb").read(5)
    if Path(filename).suffix.lower() == ".pdf" and head != b"%PDF-":
        raise RaceLogError("this file is named .pdf but is not a PDF")
    folder = diplomas_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / _safe_name(filename)
    if path is not None and path.resolve() == target.resolve():
        pass                                         # already in the folder: link only
    else:
        tmp = target.with_name(target.name + ".tmp")
        if data is not None:
            tmp.write_bytes(data)
        else:
            shutil.copyfile(path, tmp)
        tmp.replace(target)
    update(cfg, race_id, {"diploma": target.name}, source=source)
    return target.name


# ---- import and export --------------------------------------------------------------------

def import_csv(cfg: Config, path: Path, columns: dict[str, str], date_format: str | None = None,
               source: str = "import") -> dict:
    """Add the races of a CSV file. `columns` maps field -> header in the file (`name` and
    `date` required). A row whose date and name are already in the log is skipped, so the
    import can be repeated. Returns {added, skipped, failed: [reasons]}."""
    unknown = sorted(set(columns) - set(FIELDS))
    if unknown:
        raise RaceLogError(f"unknown field(s) in the column mapping: {', '.join(unknown)}")
    if "name" not in columns or "date" not in columns:
        raise RaceLogError("the column mapping must name at least 'name' and 'date'")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    absent = [header for header in columns.values() if header not in raw.columns]
    if absent:
        raise RaceLogError(f"{Path(path).name} lacks column(s): {', '.join(map(repr, absent))}")
    existing = table(cfg)
    seen = {(f"{d:%Y-%m-%d}", _fold(n)) for d, n in zip(existing["date"], existing["name"])
            if pd.notna(d)}
    added, skipped, failed = 0, 0, []
    for number, row in enumerate(raw.to_dict("records"), start=2):
        values = {field: row[header] for field, header in columns.items()}
        try:
            cleaned = _clean(values, date_format)
            if not cleaned.get("name") or not cleaned.get("date"):
                raise RaceLogError("no name or date")
            key = (cleaned["date"], _fold(cleaned["name"]))
            if key in seen:
                skipped += 1
                continue
            add(cfg, cleaned, source=source)
            seen.add(key)
            added += 1
        except RaceLogError as exc:
            failed.append(f"line {number}: {exc}")
    return {"added": added, "skipped": skipped, "failed": failed}


def _clock(seconds) -> str:
    if is_empty(seconds):
        return ""
    total = int(round(float(seconds)))
    return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"


def export_frame(cfg: Config | None = None) -> pd.DataFrame:
    """The whole log as a sheet: one row per race, newest first, readable headers, times
    as h:mm:ss, ranks with their percentage. What `export` writes."""
    cfg = cfg or load_config()
    races = table(cfg).sort_values(["date", "id"], ascending=False)
    out = pd.DataFrame(index=races.index)
    after = {"total_all": "rank_pct", "total_gender": "rank_gender_pct",
             "total_category": "rank_category_pct"}
    for name, (kind, label) in FIELDS.items():
        column = races[name]
        if kind == "date":
            out[label] = column.dt.strftime("%Y-%m-%d")
        elif kind == "duration":
            out[label] = column.map(_clock)
        elif kind == "int":
            out[label] = column.map(lambda v: "" if is_empty(v) else str(int(v)))
        elif kind == "number":
            out[label] = column.map(lambda v: "" if is_empty(v) else f"{v:g}")
        else:
            out[label] = column.fillna("")
        if name in after:
            pct = races[after[name]]
            out[PCT_LABELS[after[name]]] = pct.map(lambda v: "" if is_empty(v) else f"{v:.2f}%")
    return out.reset_index(drop=True)
