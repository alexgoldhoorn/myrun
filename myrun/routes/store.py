"""Saved route analyses: one folder per route under `<cache_dir>/routes/`.

`save()` in analyze.py writes sections.csv, route.gpx and profile.png; this module adds
meta.json (summary, notes, the text report, where the route came from) and points.parquet
(the resampled points with heights and OSM classes), and reads them back for the dashboard.
Folders written before meta.json existed still list, with only their name.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from myrun.config import Config, load_config

META = "meta.json"
POINTS = "points.parquet"
SOURCE_GPX = "source.gpx"    # a copy of the input GPX, so the route can be analyzed again
UPLOADS = "_uploads"          # GPX files uploaded through the dashboard, kept for re-runs
# The points columns kept for the page (the rest is intermediate).
POINT_COLUMNS = ["dist_m", "lat", "lon", "ele", "ele_raw", "ele_dem", "trail_type", "surface",
                 "technicality", "time_s", "hr", "way_id"]


def routes_dir(cfg: Config | None = None) -> Path:
    cfg = cfg or load_config()
    return Path(cfg.cache_dir) / "routes"


def _plain(value):
    """JSON-safe copy: numpy scalars to Python, NaN to None, Timestamps to text."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def activity_id_of(source: str) -> str | None:
    """`activity:activity-123` or `activity:123` -> `123`; None for a GPX source."""
    if not source.startswith("activity:"):
        return None
    return source.removeprefix("activity:").removeprefix("activity-")


def file_sha1(path: Path) -> str | None:
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def identity(source: str) -> str:
    """What makes two analyses the same route: the activity id, or the GPX content (the same
    file has another path on the host, in the container and after a move to done/)."""
    if source.startswith("gpx:"):
        digest = file_sha1(Path(source.removeprefix("gpx:")))
        if digest:
            return f"sha1:{digest}"
    return source


def meta_identity(meta: dict) -> str:
    return f"sha1:{meta['gpx_sha1']}" if meta.get("gpx_sha1") else meta.get("source", "")


def write(analysis, out: Path, report_text: str, *, origin: str = "") -> None:
    """meta.json and points.parquet beside the other outputs. `origin` says how it was
    started (cli, dashboard, inbox, mcp); the original GPX file name is kept when known."""
    track = analysis.track
    gpx_name = gpx_sha1 = None
    if track.source.startswith("gpx:"):
        src = Path(track.source.removeprefix("gpx:"))
        gpx_name, gpx_sha1 = src.name, file_sha1(src)
        if src.resolve() == (out / SOURCE_GPX).resolve():      # a re-run: keep the first name
            try:
                gpx_name = json.loads((out / META).read_text()).get("gpx_name") or gpx_name
            except (OSError, ValueError):
                pass
        elif src.is_file():
            shutil.copyfile(src, out / SOURCE_GPX)
    meta = {
        "name": track.name,
        "source": track.source,
        "activity_id": activity_id_of(track.source),
        "gpx_name": gpx_name,
        "gpx_sha1": gpx_sha1,
        "created": datetime.now().isoformat(timespec="seconds"),
        "origin": origin,
        "step_m": analysis.step_m,
        "dem": analysis.dem_name,
        "attribution": analysis.attribution,
        "summary": analysis.summary,
        "notes": analysis.notes,
        "report": report_text,
    }
    (out / META).write_text(json.dumps(_plain(meta), indent=1, ensure_ascii=False))
    cols = [c for c in POINT_COLUMNS if c in analysis.points]
    pts = analysis.points[cols].copy()
    if "way_id" in pts:            # ints and None: a nullable int column, not objects
        pts["way_id"] = pd.to_numeric(pts["way_id"], errors="coerce").astype("Int64")
    pts.to_parquet(out / POINTS, index=False)


def _row(folder: Path) -> dict:
    meta_path = folder / META
    row = {"folder": folder.name, "name": folder.name, "source": "", "activity_id": None,
           "created": pd.Timestamp(folder.stat().st_mtime, unit="s"), "origin": ""}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            return row
        s = meta.get("summary") or {}
        surface = s.get("surface") or {}
        row.update(name=meta.get("name") or folder.name, source=meta.get("source", ""),
                   activity_id=meta.get("activity_id"), origin=meta.get("origin", ""),
                   created=_when(meta.get("created")) or row["created"],
                   distance_km=s.get("distance_km"), d_plus_m=s.get("d_plus_m"),
                   d_minus_m=s.get("d_minus_m"), max_ele_m=s.get("max_ele_m"),
                   climbs=s.get("climbs"), technical_km=_technical_km(surface),
                   matched=surface.get("matched_share"))
    return row


def _when(text) -> pd.Timestamp | None:
    try:
        return pd.Timestamp(text) if text else None
    except (TypeError, ValueError):
        return None


def _technical_km(surface: dict) -> float | None:
    km = (surface.get("type_km") or {}).get("technical singletrack")
    return km if km is not None else None


def list_all(cfg: Config | None = None) -> pd.DataFrame:
    """Every saved analysis, newest first (one row per folder that has outputs)."""
    root = routes_dir(cfg)
    rows = []
    for p in sorted(root.iterdir()) if root.is_dir() else []:
        try:
            if p.is_dir() and not p.name.startswith(("_", ".")) and (
                    (p / META).is_file() or (p / "sections.csv").is_file()):
                rows.append(_row(p))
        except OSError:          # deleted by another process while listing
            continue
    columns = ["folder", "name", "created", "distance_km", "d_plus_m", "d_minus_m", "max_ele_m",
               "climbs", "technical_km", "matched", "activity_id", "source", "origin"]
    df = pd.DataFrame(rows).reindex(columns=columns)
    return df.sort_values("created", ascending=False, kind="stable").reset_index(drop=True)


@dataclass
class Stored:
    folder: Path
    meta: dict
    sections: pd.DataFrame
    points: pd.DataFrame | None
    files: dict[str, Path] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.meta.get("name") or self.folder.name


def folder_path(name: str, cfg: Config | None = None) -> Path:
    """The folder of a saved analysis by its folder name; ValueError if it escapes routes/."""
    root = routes_dir(cfg).resolve()
    path = (root / name).resolve()
    if path.parent != root or name.startswith(("_", ".")):
        raise ValueError(f"not an analysis folder: {name!r}")
    return path


def load(name: str, cfg: Config | None = None) -> Stored:
    folder = folder_path(name, cfg)
    if not folder.is_dir():
        raise FileNotFoundError(f"no saved analysis {name!r}")
    meta = {}
    if (folder / META).is_file():
        meta = json.loads((folder / META).read_text())
    sections = pd.read_csv(folder / "sections.csv") if (folder / "sections.csv").is_file() \
        else pd.DataFrame()
    points = pd.read_parquet(folder / POINTS) if (folder / POINTS).is_file() else None
    files = {k: folder / f for k, f in (("sections", "sections.csv"), ("gpx", "route.gpx"),
                                        ("profile", "profile.png")) if (folder / f).is_file()}
    return Stored(folder, meta, sections, points, files)


def rerun_source(stored: Stored) -> dict | None:
    """Arguments for analyze.run() that redo this analysis in its own folder, or None."""
    if stored.meta.get("activity_id"):
        return {"activity": stored.meta["activity_id"], "out_dir": stored.folder}
    if (stored.folder / SOURCE_GPX).is_file():
        return {"gpx": stored.folder / SOURCE_GPX, "out_dir": stored.folder}
    return None


def find_activity(activity_id: str, cfg: Config | None = None) -> str | None:
    """Folder name of the newest saved analysis of this activity, or None."""
    want = str(activity_id).removeprefix("activity-")
    df = list_all(cfg)
    hits = df[df["activity_id"].astype(str) == want]
    return None if hits.empty else hits.iloc[0]["folder"]


def delete(name: str, cfg: Config | None = None) -> None:
    """Remove a saved analysis; already gone is fine."""
    shutil.rmtree(folder_path(name, cfg), ignore_errors=True)


def keep_upload(filename: str, data: bytes, cfg: Config | None = None) -> Path:
    """Store an uploaded GPX under routes/_uploads/ (same name = same route, re-run overwrites)."""
    safe = "".join(c if c.isalnum() or c in "-_. " else "_" for c in Path(filename).name).strip(" .")
    if not safe.lower().endswith(".gpx"):
        safe = (safe or "upload") + ".gpx"
    folder = routes_dir(cfg) / UPLOADS
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / safe
    path.write_bytes(data)
    return path
