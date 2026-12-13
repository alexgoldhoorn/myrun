"""A drop folder for GPX files: each one is analyzed, saved, and moved to done/ or failed/.

Used by the `inbox` command (for a scheduled job) and by the dashboard's "Analyze now".
Only `.gpx` files are taken; files starting with "." (partial uploads) or "00-" (the folder's
own README and status files) are left alone, anything else is reported as ignored.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from myrun.config import Config, load_config
from myrun.routes.track import TrackError

DONE, FAILED = "done", "failed"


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


def scan(folder: Path) -> tuple[list[Path], list[str]]:
    """(GPX files waiting, other file names that will never be taken)."""
    folder = Path(folder)
    if not folder.is_dir():
        return [], []
    files = [p for p in sorted(folder.iterdir()) if p.is_file() and not _own(p.name)]
    return ([p for p in files if p.suffix.lower() == ".gpx"],
            [p.name for p in files if p.suffix.lower() != ".gpx"])


def _move(path: Path, sub: str) -> Path:
    """Move into <folder>/<sub>/ with the date in front; never overwrites."""
    target_dir = path.parent / sub
    target_dir.mkdir(exist_ok=True)
    stamp = datetime.now()
    target = target_dir / f"{stamp:%Y-%m-%d}_{path.name}"
    if target.exists():
        target = target_dir / f"{stamp:%Y-%m-%d_%H%M%S}_{path.name}"
    shutil.move(str(path), str(target))
    return target


def process_one(path: Path, cfg: Config | None = None, *, surface: bool = True,
                origin: str = "inbox") -> Result:
    from myrun.routes.analyze import run

    cfg = cfg or load_config()
    path = Path(path)
    try:
        result, folder = run(gpx=path, cfg=cfg, surface=surface, origin=origin)
    except (TrackError, ValueError, OSError) as exc:
        moved = _move(path, FAILED)
        return Result(path.name, False, error=str(exc)[:300], moved_to=f"{FAILED}/{moved.name}")
    except Exception as exc:  # noqa: BLE001 - a broken file must not block the rest of the folder
        moved = _move(path, FAILED)
        return Result(path.name, False, error=f"{type(exc).__name__}: {exc}"[:300],
                      moved_to=f"{FAILED}/{moved.name}")
    moved = _move(path, DONE)
    s = result.summary
    return Result(path.name, True, folder=folder, name=result.track.name,
                  distance_km=round(s["distance_km"], 2), d_plus_m=round(s["d_plus_m"]),
                  moved_to=f"{DONE}/{moved.name}")


def process(folder: Path, cfg: Config | None = None, *, surface: bool = True,
            origin: str = "inbox") -> tuple[list[Result], list[str]]:
    """Analyze every waiting GPX; returns the results and the ignored file names."""
    waiting, ignored = scan(folder)
    return [process_one(p, cfg, surface=surface, origin=origin) for p in waiting], ignored
