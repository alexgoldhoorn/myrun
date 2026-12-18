"""OSM way tags for surface and trail type, read once from a .pbf extract.

Valhalla's map matching gives a way id per point but only coarse attributes (its own surface
class, use, sac_scale). The classification needs the raw tags (tracktype, smoothness,
mtb:scale, trail_visibility, width...), so `extract_way_tags` keeps those for every way with a
`highway` tag in a small Parquet file (`<cache_dir>/osm/way_tags.parquet`). After that the
.pbf is not needed until the next OSM refresh.

Data © OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OSM_ATTRIBUTION = "Map data © OpenStreetMap contributors (ODbL)"
TAGS = ("highway", "surface", "tracktype", "smoothness", "sac_scale", "mtb:scale",
        "trail_visibility", "width", "incline", "footway", "foot", "access", "name",
        "informal", "overgrown")


def default_path(cache_dir: Path) -> Path:
    return Path(cache_dir) / "osm" / "way_tags.parquet"


def extract_way_tags(pbf: Path, out: Path) -> int:
    """Write the TAGS of every highway way in `pbf` to `out` (Parquet). Returns the row count."""
    import osmium

    rows: dict[str, list] = {"way_id": [], **{t: [] for t in TAGS}}

    class Handler(osmium.SimpleHandler):
        def way(self, w):
            tags = w.tags
            if "highway" not in tags:
                return
            rows["way_id"].append(w.id)
            for t in TAGS:
                rows[t].append(tags.get(t))

    Handler().apply_file(str(pbf), locations=False)
    df = pd.DataFrame(rows)
    for t in TAGS:
        df[t] = df[t].astype("category")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    return len(df)


def load_way_tags(path: Path, way_ids) -> pd.DataFrame:
    """Tags for the given way ids (indexed by way_id); ids not in the file are left out."""
    ids = sorted({int(w) for w in way_ids if w is not None and w == w})
    if not ids or not Path(path).is_file():
        return pd.DataFrame(columns=list(TAGS)).rename_axis("way_id")
    df = pd.read_parquet(path, filters=[("way_id", "in", ids)])
    for t in TAGS:              # a file extracted before a tag was added lacks its column
        df[t] = df[t].astype("object") if t in df else None
    return df.drop_duplicates("way_id").set_index("way_id")
