"""Your own notes on stretches of trail: what no map knows ("loose rocks, narrow, overgrown in
summer").

A note is written against a saved analysis and a km range ("Antena km 12-14"). It keeps the
place, not the km: the route's points in that range (every ~20 m, with the OSM way under
each), so the note shows on every analysis whose route passes there, in either direction,
at the km where that route passes.

Notes are typed by hand and cannot be made again, so they live in one small JSON file under
the routes folder (`_trail/notes.json`): include it in backups.
"""

from __future__ import annotations

import json
import re
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from myrun.config import Config
from myrun.routes import store
from myrun.routes.terrain import locked, trail_dir

NOTES = "notes.json"
MAX_TEXT = 500
KEEP_EVERY_M = 20.0        # the note's place is kept as a point every ~20 m
MATCH_M = 25.0             # a route point within this of the note's place is on it ...
SAME_SPOT_M = 8.0          # ... on another OSM way only when this close (a junction)
GAP_M = 100.0              # gaps shorter than this inside a match are closed
MIN_MATCH_M = 50.0         # a shorter overlap is a crossing, not the stretch ...
MIN_MATCH_NO_WAY_M = 150.0  # ... and without OSM ways on one side (a crossing spans ~50 m)
LOCK = ".notes.lock"

# Words (English, Spanish, Catalan, Dutch) that set a tag. A stem of 4+ letters matches the
# start of a word ("rock" -> rocky); shorter ones only the whole word.
TAG_WORDS = {
    "rocks": "rock stone stones scree piedra piedras roca rocas pedra pedres pedregal tartera steen stenen rots",
    "roots": "root roots raiz raices arrel arrels wortel wortels",
    "sand": "sand sandy arena sorra zand",
    "mud": "mud muddy barro fang modder",
    "grass": "grass hierba herba gras prado prat",
    "holes": "hole holes rut ruts agujero agujeros bache baches forat forats kuil kuilen",
    "loose": "loose slippery slip suelto suelta resbala relliscos rellisca glad",
    "narrow": "narrow estrecho estrecha estret estreta smal",
    "overgrown": "overgrown bush bushes bramble brambles branch branches zarza zarzas matorral "
                 "esbarzer esbarzers bardissa ramas branques struik struiken begroeid",
    "steps": "step steps stairs escalon escalones escala escales trap trappen",
    "sun": "sun sunny exposed sol soleado expuesto assolellat zon",
    "shade": "shade shady sombra ombra obaga schaduw",
    "water": "water stream river ford agua riera rio arroyo beek",
    "steep": "steep empinado empinada dret dreta steil",
    "season": "summer winter spring autumn rain verano invierno primavera otono lluvia estiu "
              "hivern tardor pluja zomer herfst regen",
}


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def parse_tags(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", _ascii(text))
    tags = []
    for tag, stems in TAG_WORDS.items():
        for stem in stems.split():
            if any(w == stem or (len(stem) >= 4 and w.startswith(stem)) for w in words):
                tags.append(tag)
                break
    return tags


# ---- the file -------------------------------------------------------------------------------

def _path(cfg: Config | None) -> Path:
    return trail_dir(cfg) / NOTES


def load_all(cfg: Config | None = None) -> list[dict]:
    try:
        notes = json.loads(_path(cfg).read_text())
    except FileNotFoundError:
        return []
    except ValueError as exc:
        raise ValueError(f"trail notes file is damaged ({_path(cfg)}): {exc}") from exc
    return notes if isinstance(notes, list) else []


def _save(notes: list[dict], cfg: Config | None) -> None:
    path = _path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(notes, indent=1, ensure_ascii=False))
    tmp.replace(path)


def add(cfg: Config | None, folder: str, from_km: float, to_km: float, text: str) -> dict:
    """A note on km `from_km`-`to_km` of the saved analysis `folder`; ValueError when the
    range or the text is unusable."""
    text = " ".join((text or "").split())
    if not text:
        raise ValueError("the note is empty")
    if len(text) > MAX_TEXT:
        raise ValueError(f"the note is longer than {MAX_TEXT} characters")
    stored = store.load(folder, cfg)
    pts = stored.points
    if pts is None or not len(pts):
        raise ValueError(f"{stored.name} has no saved points: analyze it again first")
    total = float(pts["dist_m"].iat[-1]) / 1000.0
    from_km, to_km = sorted((float(from_km), float(to_km)))
    from_km, to_km = max(0.0, from_km), min(total, to_km)
    if to_km - from_km < 0.02:
        raise ValueError(f"km range outside the route or too short (the route is {total:.1f} km)")
    d = pts["dist_m"].to_numpy() / 1000.0
    sel = pts[(d >= from_km - 1e-9) & (d <= to_km + 1e-9)]
    step = float(np.median(np.diff(pts["dist_m"]))) if len(pts) > 1 else 10.0
    sel = sel.iloc[::max(1, int(round(KEEP_EVERY_M / step)))]
    way = pd.to_numeric(sel["way_id"], errors="coerce").fillna(0).astype("int64") \
        if "way_id" in sel else pd.Series(0, index=sel.index)
    note = {
        "id": uuid.uuid4().hex[:8],
        "text": text,
        "tags": parse_tags(text),
        "created": datetime.now().isoformat(timespec="seconds"),
        "route": stored.name, "folder": folder,
        "from_km": round(from_km, 2), "to_km": round(to_km, 2),
        "points": [[round(float(a), 6), round(float(b), 6), int(w)]
                   for a, b, w in zip(sel["lat"], sel["lon"], way)],
    }
    with locked(cfg, name=LOCK):
        notes = load_all(cfg)
        notes.append(note)
        _save(notes, cfg)
    return note


def delete(cfg: Config | None, note_id: str) -> dict:
    with locked(cfg, name=LOCK):
        notes = load_all(cfg)
        keep = [n for n in notes if n.get("id") != note_id]
        if len(keep) == len(notes):
            raise ValueError(f"no trail note with id {note_id!r}")
        _save(keep, cfg)
    return next(n for n in notes if n.get("id") == note_id)


# ---- notes on a route -----------------------------------------------------------------------

def _metres(lat0: float, lat, lon, plat, plon) -> np.ndarray:
    """Distance (m) between every route point (rows) and note point (columns), flat-earth."""
    k = 111_320.0
    dy = (np.asarray(lat)[:, None] - np.asarray(plat)[None, :]) * k
    dx = (np.asarray(lon)[:, None] - np.asarray(plon)[None, :]) * k * np.cos(np.radians(lat0))
    return np.hypot(dx, dy)


def _runs(mask: np.ndarray, step: float) -> list[tuple[int, int]]:
    gap = int(GAP_M / step)
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs, a, b = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - b <= gap + 1:
            b = i
        else:
            runs.append((a, b))
            a = b = i
    runs.append((a, b))
    return runs


def on_route(points: pd.DataFrame, notes: list[dict]) -> list[dict]:
    """The notes this route passes: [{note, from_km, to_km}] in route order (a note the route
    passes twice is listed twice)."""
    if points is None or not len(points) or not notes:
        return []
    lat, lon = points["lat"].to_numpy(), points["lon"].to_numpy()
    way = pd.to_numeric(points["way_id"], errors="coerce").fillna(0).astype("int64").to_numpy() \
        if "way_id" in points else np.zeros(len(points), dtype="int64")
    d_km = points["dist_m"].to_numpy() / 1000.0
    step = float(np.median(np.diff(points["dist_m"]))) if len(points) > 1 else 10.0
    pad = MATCH_M / 111_320.0 * 2
    out = []
    for note in notes:
        p = np.asarray(note.get("points") or [], dtype=float)
        if not len(p):
            continue
        box = ((lat >= p[:, 0].min() - pad) & (lat <= p[:, 0].max() + pad)
               & (lon >= p[:, 1].min() - pad * 1.5) & (lon <= p[:, 1].max() + pad * 1.5))
        if not box.any():
            continue
        rows = np.flatnonzero(box)
        dist = _metres(float(p[0, 0]), lat[rows], lon[rows], p[:, 0], p[:, 1])
        near = dist.argmin(axis=1)
        dmin = dist[np.arange(len(rows)), near]
        nway, rway = p[near, 2].astype("int64"), way[rows]
        same = (nway == 0) | (rway == 0) | (nway == rway)
        hit = np.zeros(len(points), dtype=bool)
        hit[rows] = ((dmin <= MATCH_M) & same) | (dmin <= SAME_SPOT_M)
        note_m = max(KEEP_EVERY_M, (note.get("to_km", 0) - note.get("from_km", 0)) * 1000)
        for a, b in _runs(hit, step):
            known_ways = (way[a:b + 1] != 0).all() and (p[:, 2] != 0).all()
            need = min(MIN_MATCH_M if known_ways else MIN_MATCH_NO_WAY_M, 0.8 * note_m)
            if (b - a + 1) * step >= need:
                out.append({"note": note, "from_km": round(float(d_km[a]), 2),
                            "to_km": round(float(d_km[b]), 2)})
    return sorted(out, key=lambda r: r["from_km"])


def describe(note: dict) -> str:
    tags = f" [{', '.join(note['tags'])}]" if note.get("tags") else ""
    return (f"{note['text']}{tags} (note {note['id']}, {note.get('created', '')[:10]}, "
            f"on {note.get('route', '?')} km {note.get('from_km', 0):g}-{note.get('to_km', 0):g})")
