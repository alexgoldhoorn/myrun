"""Terrain heights from a digital elevation model, in place of GPS or barometric heights.

`copernicus` is Copernicus GLO-30 (30 m, worldwide), read from the open AWS bucket and kept
under `<cache_dir>/dem/` (about 22 MB per 1°×1° tile; the area around Barcelona is two or three
tiles). It is a surface model: on forest trails part of the canopy is in it, which can add
height noise; the analysis reports the GPX heights beside it so a difference shows.

Licence: Copernicus DEM GLO-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH
2014-2018, provided under COPERNICUS by the European Union and ESA; free use with attribution.

A better bare-earth model for Catalonia (ICGC 5 m) can be added as another source with the
same `heights(lat, lon)` method.
"""

from __future__ import annotations

import logging
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

COPERNICUS_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif")
COPERNICUS_ATTRIBUTION = "Copernicus DEM GLO-30 © DLR/Airbus, provided under COPERNICUS by the EU and ESA"
DOWNLOAD_TIMEOUT_S = 120


class DemError(RuntimeError):
    """A tile could not be fetched or read."""


def _tile_name(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return (f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_"
            f"{ew}{abs(lon_floor):03d}_00_DEM")


class Copernicus30:
    name = "copernicus-glo30"
    attribution = COPERNICUS_ATTRIBUTION

    def __init__(self, cache_dir: Path):
        self.dir = Path(cache_dir) / "dem" / "copernicus-glo30"
        self._tiles: dict[str, Path | None] = {}

    def _path(self, name: str) -> Path | None:
        """The local tile file, downloading it once. None when the tile does not exist (sea)."""
        return cached_download(COPERNICUS_URL.format(name=name), self.dir / f"{name}.tif",
                               f"DEM tile {name}")

    def _tile(self, lat_floor: int, lon_floor: int) -> Path | None:
        name = _tile_name(lat_floor, lon_floor)
        if name not in self._tiles:
            self._tiles[name] = self._path(name)
        return self._tiles[name]

    def heights(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Bilinear terrain height (m) at each point; NaN where there is no tile (sea).

        Only the window of each tile around the route is read (float32): a whole tile is
        3600x3600 pixels, ~100 MB as float64, too much for a small container."""
        import rasterio
        from rasterio.windows import Window

        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        out = np.full(len(lat), np.nan)
        keys = np.stack([np.floor(lat), np.floor(lon)], axis=1).astype(int)
        for la, lo in {tuple(k) for k in keys}:
            sel = (keys[:, 0] == la) & (keys[:, 1] == lo)
            path = self._tile(la, lo)
            if path is None:
                continue
            try:
                with rasterio.open(path) as src:
                    cols, rows = ~src.transform @ (lon[sel], lat[sel])
                    # Pixel centres sit half a pixel in from the corner the transform describes.
                    rows, cols = np.asarray(rows) - 0.5, np.asarray(cols) - 0.5
                    r0 = int(np.clip(np.floor(rows.min()) - 1, 0, src.height - 2))
                    c0 = int(np.clip(np.floor(cols.min()) - 1, 0, src.width - 2))
                    r1 = int(np.clip(np.ceil(rows.max()) + 2, r0 + 2, src.height))
                    c1 = int(np.clip(np.ceil(cols.max()) + 2, c0 + 2, src.width))
                    data = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
                    if src.nodata is not None:
                        data[data == src.nodata] = np.nan
            except rasterio.errors.RasterioIOError as exc:
                raise DemError(f"DEM tile {path.name}: {exc}") from exc
            out[sel] = _bilinear(data, rows - r0, cols - c0)
        return out


def cached_download(url: str, path: Path, what: str) -> Path | None:
    """`path`, downloading `url` there once. None when the server has no such file (a
    `.missing` marker remembers that); DemError when it cannot be fetched right now. A
    half-downloaded file never stays behind."""
    missing = path.with_suffix(".missing")
    if path.is_file():
        return path
    if missing.is_file():
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", what)
    tmp = None
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
            with os.fdopen(fd, "wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
        os.replace(tmp, path)
        tmp = None
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 404):      # S3 answers 403 for a key that is not there
            missing.touch()
            return None
        raise DemError(f"{what}: HTTP {exc.code}") from exc
    except OSError as exc:
        raise DemError(f"{what}: {exc}") from exc
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
    return path


def _bilinear(grid: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    h, w = grid.shape
    r0 = np.clip(np.floor(rows).astype(int), 0, h - 2)
    c0 = np.clip(np.floor(cols).astype(int), 0, w - 2)
    fr = np.clip(rows - r0, 0, 1)
    fc = np.clip(cols - c0, 0, 1)
    top = grid[r0, c0] * (1 - fc) + grid[r0, c0 + 1] * fc
    bottom = grid[r0 + 1, c0] * (1 - fc) + grid[r0 + 1, c0 + 1] * fc
    return top * (1 - fr) + bottom * fr


SOURCES = {"copernicus": Copernicus30}


def get_source(name: str, cache_dir: Path):
    """A DEM source by name ('copernicus'), or None for 'none' (use the GPX heights)."""
    if name == "none":
        return None
    try:
        return SOURCES[name](cache_dir)
    except KeyError:
        raise ValueError(f"unknown DEM source {name!r}; choose from: none, {', '.join(SOURCES)}") from None
