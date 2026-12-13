"""A drop folder for GPX files: each one is analyzed, saved, and moved to done/ or failed/.

Used by the `inbox` command (for a scheduled job) and by the dashboard's "Analyze now".
Only `.gpx` files are taken; files starting with "." (partial uploads) or "00-" (the folder's
own README and status files) are left alone, anything else is reported as ignored.

A file is first claimed by renaming it into `.processing/` (atomic on one filesystem), so a
scheduled run and the dashboard's button never analyze the same file twice; a claim left by
a crashed run goes back to the folder after STALE_CLAIM_S.
"""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from myrun.config import Config, load_config
from myrun.routes.track import TrackError

DONE, FAILED, CLAIMED = "done", "failed", ".processing"
STALE_CLAIM_S = 3600          # chosen (by Claude): no analysis takes anywhere near an hour


@dataclass
class Result:
    file: str
    ok: bool
    folder: str = ""          # analysis folder under routes/, when ok
    name: str = ""
    distance_km: float | None = None
    d_plus_m: float | None = None
    error: str = ""
    moved_to: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _own(name: str) -> bool:
    return name.startswith((".", "00-")) or name.lower() in ("readme.txt", "readme.md")


def scan(folder: Path, settle_s: float = 0.0) -> tuple[list[Path], list[str]]:
    """(GPX files waiting, other file names that will never be taken). With `settle_s`, a GPX
    modified less than that many seconds ago is left out (it may still be uploading)."""
    folder = Path(folder)
    if not folder.is_dir():
        return [], []
    files = [p for p in sorted(folder.iterdir()) if p.is_file() and not p.is_symlink()
             and not _own(p.name)]
    now = time.time()
    gpx = [p for p in files if p.suffix.lower() == ".gpx" and now - p.stat().st_mtime >= settle_s]
    return gpx, [p.name for p in files if p.suffix.lower() != ".gpx"]


def _claim(path: Path) -> Path | None:
    """Rename into .processing/; None when another run took it first."""
    claimed = path.parent / CLAIMED
    claimed.mkdir(exist_ok=True)
    target = claimed / path.name
    if target.exists():
        target = claimed / f"{time.time_ns()}_{path.name}"
    try:
        os.rename(path, target)
    except FileNotFoundError:
        return None
    os.utime(target)      # the claim's age, not the file's: an old upload is not a stale claim
    return target


def release_stale(folder: Path, now: float | None = None) -> list[str]:
    """Claims older than STALE_CLAIM_S (a run that died) go back to the folder."""
    claimed = Path(folder) / CLAIMED
    now = time.time() if now is None else now
    back = []
    for p in sorted(claimed.iterdir()) if claimed.is_dir() else []:
        if p.is_file() and now - p.stat().st_mtime > STALE_CLAIM_S:
            target = Path(folder) / p.name
            if not target.exists():
                os.rename(p, target)
                back.append(p.name)
    return back


def _move(path: Path, sub: str, inbox: Path | None = None) -> Path:
    """Move into <inbox>/<sub>/ with the date in front; never overwrites."""
    target_dir = (inbox or path.parent) / sub
    target_dir.mkdir(exist_ok=True)
    stamp = datetime.now()
    target = target_dir / f"{stamp:%Y-%m-%d}_{path.name}"
    if target.exists():
        target = target_dir / f"{stamp:%Y-%m-%d_%H%M%S}_{path.name}"
    shutil.move(str(path), str(target))
    return target


def process_one(path: Path, cfg: Config | None = None, *, surface: bool = True,
                origin: str = "inbox") -> Result | None:
    """Analyze one GPX of the drop folder; None when another run claimed it first."""
    from myrun.routes.analyze import run

    cfg = cfg or load_config()
    path = Path(path)
    inbox = path.parent
    claimed = _claim(path)
    if claimed is None:
        return None
    try:
        result, folder = run(gpx=claimed, cfg=cfg, surface=surface, origin=origin)
    except (TrackError, ValueError, OSError) as exc:
        moved = _move(claimed, FAILED, inbox)
        return Result(path.name, False, error=str(exc)[:300], moved_to=f"{FAILED}/{moved.name}")
    except Exception as exc:  # noqa: BLE001 - a broken file must not block the rest of the folder
        moved = _move(claimed, FAILED, inbox)
        return Result(path.name, False, error=f"{type(exc).__name__}: {exc}"[:300],
                      moved_to=f"{FAILED}/{moved.name}")
    moved = _move(claimed, DONE, inbox)
    s = result.summary
    return Result(path.name, True, folder=folder, name=result.track.name,
                  distance_km=round(s["distance_km"], 2), d_plus_m=round(s["d_plus_m"]),
                  moved_to=f"{DONE}/{moved.name}")


def process(folder: Path, cfg: Config | None = None, *, surface: bool = True,
            origin: str = "inbox", settle_s: float = 0.0) -> tuple[list[Result], list[str]]:
    """Analyze every waiting GPX; returns the results and the ignored file names."""
    release_stale(folder)
    waiting, ignored = scan(folder, settle_s)
    results = [process_one(p, cfg, surface=surface, origin=origin) for p in waiting]
    return [r for r in results if r is not None], ignored
