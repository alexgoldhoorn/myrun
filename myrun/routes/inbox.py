"""A drop folder for GPX files: each one is analyzed, saved, and moved to done/ or failed/.

Used by the `inbox` command (for a scheduled job) and by the dashboard's "Analyze now".
Only `.gpx` files are taken; files starting with "." (partial uploads) or "00-" (the folder's
own README and status files) are left alone, anything else is reported as ignored.

A file is first claimed by renaming it into `.processing/` (atomic on one filesystem), so a
scheduled run and the dashboard's button never analyze the same file twice; a claim left by
a crashed run goes back to the folder after STALE_CLAIM_S.

A failure of the terrain-height download (network, server) is not the file's fault: the file
goes back to the folder for the next run, until RETRY_FOR_S after its first such failure.
A file that fails for good goes to failed/ with `<name>.txt` beside it giving the reason.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from myrun.config import Config, load_config
from myrun.routes.dem import DemError
from myrun.routes.track import TrackError

DONE, FAILED, CLAIMED = "done", "failed", ".processing"
STALE_CLAIM_S = 3600          # chosen (by Claude): no analysis takes anywhere near an hour
RETRY_FOR_S = 6 * 3600        # chosen (by Claude): a DEM outage longer than this is reported
RETRIES = ".retries.json"     # file name -> time of its first download failure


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
    retry: bool = False       # put back for the next run (terrain heights not available now)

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
    gpx = [p for p in files if p.suffix.lower() == ".gpx" and now - _mtime(p, now) >= settle_s]
    return gpx, [p.name for p in files if p.suffix.lower() != ".gpx"]


def _mtime(path: Path, default: float) -> float:
    try:
        return path.stat().st_mtime
    except FileNotFoundError:     # taken by another run meanwhile
        return default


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
        if p.is_file() and now - _mtime(p, now) > STALE_CLAIM_S:
            target = Path(folder) / p.name
            if not target.exists():
                try:
                    os.rename(p, target)
                except FileNotFoundError:
                    continue
                back.append(p.name)
    return back


def _retries(inbox: Path) -> dict:
    try:
        return json.loads((inbox / RETRIES).read_text())
    except (OSError, ValueError):
        return {}


def _set_retry(inbox: Path, name: str, first: float | None) -> None:
    data = _retries(inbox)
    if first is None:
        if data.pop(name, None) is None:
            return
    else:
        data[name] = first
    try:
        (inbox / RETRIES).write_text(json.dumps(data))
    except OSError:
        pass


def _fail(claimed: Path, inbox: Path, name: str, error: str) -> Result:
    moved = _move(claimed, FAILED, inbox)
    try:
        moved.with_name(moved.name + ".txt").write_text(f"{name} could not be analyzed:\n{error}\n")
    except OSError:
        pass
    _set_retry(inbox, name, None)
    return Result(name, False, error=error, moved_to=f"{FAILED}/{moved.name}")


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
    except DemError as exc:
        first = _retries(inbox).get(path.name, time.time())
        if time.time() - first < RETRY_FOR_S and not (inbox / path.name).exists():
            os.rename(claimed, inbox / path.name)
            _set_retry(inbox, path.name, first)
            return Result(path.name, False, error=f"terrain heights not available ({exc}); "
                          "will try again", retry=True)
        return _fail(claimed, inbox, path.name, f"terrain heights not available for hours: {exc}"[:300])
    except (TrackError, ValueError, OSError) as exc:
        return _fail(claimed, inbox, path.name, str(exc)[:300])
    except Exception as exc:  # noqa: BLE001 - a broken file must not block the rest of the folder
        return _fail(claimed, inbox, path.name, f"{type(exc).__name__}: {exc}"[:300])
    _set_retry(inbox, path.name, None)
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
    try:
        (folder / CLAIMED).rmdir()          # only when empty: no stray folder for the user
    except OSError:
        pass
    return [r for r in results if r is not None], ignored
