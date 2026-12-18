"""Trail type, surface and technicality per point, from OSM via Valhalla map matching.

`match` sends the resampled route to Valhalla's `trace_attributes` and gets the OSM way under
each point. `classify` turns the way's raw tags (from `osm.load_way_tags`) into a trail type,
a surface group and a technicality score with the rules in `surface_rules.yaml`. A point
Valhalla cannot match, or a way without the tag a rule needs, stays "unknown".
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from myrun.routes.profile import centred_grade

DEFAULT_VALHALLA_URL = "http://127.0.0.1:8002"
RULES_FILE = Path(__file__).with_name("surface_rules.yaml")
TRAIL_TYPES = ("road", "paved path", "track", "singletrack", "technical singletrack", "steps",
               "unknown")
SURFACE_GROUPS = ("paved", "compacted", "gravel", "dirt", "rocky", "unknown")
NARROW = ("singletrack", "technical singletrack", "steps")
ROUGH = ("rocky", "gravel")
# Chosen (by Claude): Valhalla's trace endpoint caps the shape (16 000 points by default);
# smaller chunks keep each request quick and the server's memory low.
CHUNK_POINTS = 4000
REQUEST_TIMEOUT_S = 60
# Chosen (by Claude): GPS on forest trails is often 10-20 m off; a 30 m search radius finds
# the path without jumping to a parallel road further away.
SEARCH_RADIUS_M = 30
SAC_LEVELS = {"hiking": 1, "mountain_hiking": 2, "demanding_mountain_hiking": 3,
              "alpine_hiking": 4, "demanding_alpine_hiking": 5, "difficult_alpine_hiking": 6}


class ValhallaError(RuntimeError):
    """Valhalla is not reachable or refused the request."""


@lru_cache(maxsize=4)
def load_rules(path: str | None = None) -> dict:
    return yaml.safe_load(Path(path or RULES_FILE).read_text())


def _post(url: str, body: dict) -> dict:
    data = json.dumps(body).encode()
    request = urllib.request.Request(f"{url.rstrip('/')}/trace_attributes", data=data,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:200]
        raise ValhallaError(f"Valhalla answered HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise ValhallaError(f"Valhalla not reachable at {url}: {exc}") from exc


def match(points: pd.DataFrame, url: str = DEFAULT_VALHALLA_URL) -> pd.DataFrame:
    """Per point: way_id (None when unmatched) and match_type, plus Valhalla's own `use`
    and `surface` for reference."""
    n = len(points)
    way = np.full(n, None, dtype=object)
    kind = np.full(n, "unmatched", dtype=object)
    use = np.full(n, None, dtype=object)
    vsurface = np.full(n, None, dtype=object)
    for start in range(0, n, CHUNK_POINTS):
        chunk = points.iloc[start:start + CHUNK_POINTS]
        if len(chunk) < 2:
            continue
        body = {
            "shape": [{"lat": round(la, 6), "lon": round(lo, 6)}
                      for la, lo in zip(chunk["lat"], chunk["lon"])],
            "costing": "pedestrian",
            # Valhalla's default walker avoids anything above T1; a trail runner does not.
            "costing_options": {"pedestrian": {"max_hiking_difficulty": 6}},
            "shape_match": "map_snap",
            "trace_options": {"search_radius": SEARCH_RADIUS_M},
            "filters": {"attributes": ["edge.way_id", "edge.use", "edge.surface",
                                       "matched.edge_index", "matched.type"],
                        "action": "include"},
        }
        reply = _post(url, body)
        edges = reply.get("edges", [])
        for i, mp in enumerate(reply.get("matched_points", [])):
            j = start + i
            if j >= n:
                break
            kind[j] = mp.get("type", "unmatched")
            e = mp.get("edge_index")
            if e is None or kind[j] == "unmatched" or e >= len(edges):
                continue
            way[j] = edges[e].get("way_id")
            use[j] = edges[e].get("use")
            vsurface[j] = edges[e].get("surface")
    return pd.DataFrame({"way_id": way, "match_type": kind, "valhalla_use": use,
                         "valhalla_surface": vsurface}, index=points.index)


def _number(value) -> float | None:
    if value is None or value != value:
        return None
    found = re.match(r"\s*([0-9]+(?:[.,][0-9]+)?)", str(value))
    return float(found.group(1).replace(",", ".")) if found else None


def _holds(rule: dict, tags: dict) -> bool:
    for key, want in rule.items():
        if key == "class":
            continue
        if key == "sac_min":
            if SAC_LEVELS.get(tags.get("sac_scale") or "", 0) < want:
                return False
        elif key == "mtb_min":
            level = _number(tags.get("mtb:scale"))
            if level is None or level < want:
                return False
        elif key == "width_min":
            width = _number(tags.get("width"))
            if width is None or width < want:
                return False
        else:
            have = tags.get(key)
            have = None if have != have else have          # NaN -> None
            if want == "*":
                if have is None:
                    return False
            elif want == "-":
                if have is not None:
                    return False
            elif have not in want:
                return False
    return True


def trail_type(tags: dict | None, rules: dict) -> str:
    if not tags:
        return "unknown"
    for rule in rules["trail_type"]:
        if _holds(rule, tags):
            return rule["class"]
    return "unknown"


def surface_group(tags: dict | None, rules: dict) -> str:
    if not tags:
        return "unknown"
    value = tags.get("surface")
    if value is not None and value == value:
        for group, values in rules["surface"].items():
            if value in values:
                return group
        return "unknown"
    grade = tags.get("tracktype")
    if grade is not None and grade == grade:
        return rules["tracktype"].get(grade, "unknown")
    return "unknown"


def technicality(tags: dict | None, ttype: str, sgroup: str, grade_pct: float, rules: dict) -> int:
    t = rules["technicality"]
    score = t["trail_type"].get(ttype, 0)
    score = max(score, t["surface_group"].get(sgroup, 0))
    if tags:
        score = max(score, t["sac_scale"].get(tags.get("sac_scale") or "", 0))
        mtb = _number(tags.get("mtb:scale"))
        if mtb is not None:
            score = max(score, t["mtb_scale"].get(str(int(mtb)), 0))
        score = max(score, t["trail_visibility"].get(tags.get("trail_visibility") or "", 0))
        for key in ("smoothness", "informal", "overgrown"):     # older rule files lack these
            value = tags.get(key)
            if value is not None and value == value:
                score = max(score, (t.get(key) or {}).get(str(value), 0))
    for threshold, bonus in sorted(t["steep_bonus"], reverse=True):
        if abs(grade_pct) >= threshold:
            score += bonus
            break
    return int(min(score, 5))


def classify(points: pd.DataFrame, matched: pd.DataFrame, way_tags: pd.DataFrame,
             step_m: float, rules: dict) -> pd.DataFrame:
    """Add trail_type, surface, surface_known, technicality and way_id columns to `points`."""
    grade = centred_grade(points["ele"].to_numpy(), step_m)
    lookup = way_tags.to_dict("index") if len(way_tags) else {}
    types, groups, known, tech = [], [], [], []
    for way, g in zip(matched["way_id"], grade):
        tags = lookup.get(int(way)) if way is not None else None
        tt = trail_type(tags, rules)
        sg = surface_group(tags, rules)
        types.append(tt)
        groups.append(sg)
        known.append(sg != "unknown")
        tech.append(technicality(tags, tt, sg, g, rules) if tags else np.nan)
    out = points.copy()
    out["way_id"] = matched["way_id"].to_numpy()
    out["match_type"] = matched["match_type"].to_numpy()
    out["trail_type"] = types
    out["surface"] = groups
    out["surface_known"] = known
    out["technicality"] = tech
    return out


def _shares(values: pd.Series, labels) -> dict[str, float]:
    total = len(values)
    return {lab: float((values == lab).sum() / total) if total else 0.0 for lab in labels}


def section_surface(points: pd.DataFrame, sections: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Per section: share of each trail type and surface group, surface coverage,
    technicality (mean and max) and the technical-descent flag."""
    td = rules["technical_descent"]
    rows = []
    km = points["dist_m"].to_numpy() / 1000.0
    for _, s in sections.iterrows():
        sel = points[(km >= s["from_km"]) & (km < s["to_km"])]
        if sel.empty:
            sel = points[(km >= s["from_km"]) & (km <= s["to_km"])]
        types = _shares(sel["trail_type"], TRAIL_TYPES)
        groups = _shares(sel["surface"], SURFACE_GROUPS)
        main = max((t for t in TRAIL_TYPES if t != "unknown"), key=lambda t: types[t])
        main = main if types[main] > 0 else "unknown"
        narrow = sum(types[t] for t in NARROW) + sum(groups[g] for g in ROUGH)
        tech = sel["technicality"].dropna()
        rows.append({
            "main_type": main,
            **{f"type {t}": types[t] for t in TRAIL_TYPES},
            **{f"surface {g}": groups[g] for g in SURFACE_GROUPS},
            "surface_coverage": float(sel["surface_known"].mean()) if len(sel) else 0.0,
            "technicality": float(tech.mean()) if len(tech) else np.nan,
            "technicality_max": float(tech.max()) if len(tech) else np.nan,
            "technical_descent": bool(s["type"] == "descent"
                                      and s["max_down_pct"] <= -td["min_down_pct"]
                                      and min(narrow, 1.0) >= td["min_share"]),
        })
    return pd.DataFrame(rows, index=sections.index)


def route_surface(points: pd.DataFrame, step_m: float) -> dict:
    """Route totals: km per trail type and surface group, coverage, matched share."""
    km = step_m / 1000.0
    return {
        "type_km": {t: float((points["trail_type"] == t).sum() * km) for t in TRAIL_TYPES},
        "surface_km": {g: float((points["surface"] == g).sum() * km) for g in SURFACE_GROUPS},
        "surface_coverage": float(points["surface_known"].mean()),
        "matched_share": float((points["match_type"] != "unmatched").mean()),
    }
