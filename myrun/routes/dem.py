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
        self._tiles: dict[str, tuple[np.ndarray, object] | None] = {}

    def _path(self, name: str) -> Path | None:
        """The local tile file, downloading it once. None when the tile does not exist (sea)."""
        path = self.dir / f"{name}.tif"
        missing = self.dir / f"{name}.missing"
        if path.is_file():
            return path
        if missing.is_file():
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        url = COPERNICUS_URL.format(name=name)
        log.info("downloading DEM tile %s", name)
        try:
            with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:
                fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".part")
                with os.fdopen(fd, "wb") as out:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
            os.replace(tmp, path)
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):      # the bucket answers 403 for a key that is not there
                missing.touch()
                return None
            raise DemError(f"DEM tile {name}: HTTP {exc.code}") from exc
        except OSError as exc:
            raise DemError(f"DEM tile {name}: {exc}") from exc
        return path

    def _tile(self, lat_floor: int, lon_floor: int):
        name = _tile_name(lat_floor, lon_floor)
        if name not in self._tiles:
            path = self._path(name)
            if path is None:
                self._tiles[name] = None
            else:
                import rasterio
                with rasterio.open(path) as src:
                    data = src.read(1).astype(float)
                    if src.nodata is not None:
                        data[data == src.nodata] = np.nan
                    self._tiles[name] = (data, src.transform)
        return self._tiles[name]

    def heights(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Bilinear terrain height (m) at each point; NaN where there is no tile (sea)."""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        out = np.full(len(lat), np.nan)
        keys = np.stack([np.floor(lat), np.floor(lon)], axis=1).astype(int)
        for la, lo in {tuple(k) for k in keys}:
            sel = (keys[:, 0] == la) & (keys[:, 1] == lo)
            tile = self._tile(la, lo)
            if tile is None:
                continue
            data, transform = tile
            cols, rows = ~transform * (lon[sel], lat[sel])
            # Pixel centres sit half a pixel in from the corner the transform describes.
            out[sel] = _bilinear(data, np.asarray(rows) - 0.5, np.asarray(cols) - 0.5)
        return out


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
