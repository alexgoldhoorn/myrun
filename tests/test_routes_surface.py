"""Route analyzer, phase 2: trail type, surface, technicality. Valhalla is faked."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from myrun.routes import analyze as analyze_mod
from myrun.routes import osm, surface
from tests.test_routes import hill, line_track

RULES = surface.load_rules()

OSM_XML = """<?xml version='1.0' encoding='UTF-8'?>
<osm version="0.6" generator="test">
  <node id="1" lat="45.0" lon="6.0"/><node id="2" lat="45.001" lon="6.0"/>
  <way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="path"/>
    <tag k="sac_scale" v="demanding_mountain_hiking"/><tag k="surface" v="rock"/></way>
  <way id="11"><nd ref="1"/><nd ref="2"/><tag k="highway" v="track"/>
    <tag k="tracktype" v="grade3"/></way>
  <way id="12"><nd ref="1"/><nd ref="2"/><tag k="building" v="yes"/></way>
  <way id="13"><nd ref="1"/><nd ref="2"/><tag k="highway" v="residential"/>
    <tag k="surface" v="asphalt"/></way>
</osm>
"""


@pytest.fixture
def tags_file(tmp_path):
    src = tmp_path / "test.osm"
    src.write_text(OSM_XML)
    out = tmp_path / "way_tags.parquet"
    assert osm.extract_way_tags(src, out) == 3          # the building is not a highway
    return out


def test_extract_and_load_way_tags(tags_file):
    tags = osm.load_way_tags(tags_file, [10, 11, 99, None])
    assert sorted(tags.index) == [10, 11]
    assert tags.loc[10, "sac_scale"] == "demanding_mountain_hiking"
    assert tags.loc[11, "surface"] is None or pd.isna(tags.loc[11, "surface"])


@pytest.mark.parametrize("tags, expected", [
    ({"highway": "steps"}, "steps"),
    ({"highway": "residential"}, "road"),
    ({"highway": "track"}, "track"),
    ({"highway": "path"}, "singletrack"),
    ({"highway": "path", "sac_scale": "demanding_mountain_hiking"}, "technical singletrack"),
    ({"highway": "path", "sac_scale": "mountain_hiking"}, "singletrack"),
    ({"highway": "path", "mtb:scale": "2+"}, "technical singletrack"),
    ({"highway": "path", "surface": "scree"}, "technical singletrack"),
    ({"highway": "footway", "surface": "paving_stones"}, "paved path"),
    ({"highway": "path", "width": "3 m"}, "track"),
    ({"highway": "footway"}, "unknown"),                 # town pavement? not guessed
    ({"highway": "footway", "surface": "ground"}, "singletrack"),
    ({"highway": "construction"}, "unknown"),
    (None, "unknown"),
])
def test_trail_type_rules(tags, expected):
    assert surface.trail_type(tags, RULES) == expected


@pytest.mark.parametrize("tags, expected", [
    ({"surface": "asphalt"}, "paved"),
    ({"surface": "ground"}, "dirt"),
    ({"surface": "rock"}, "rocky"),
    ({"surface": "fine_gravel"}, "compacted"),
    ({"surface": "something_new"}, "unknown"),
    ({"tracktype": "grade3"}, "gravel"),
    ({"highway": "path"}, "unknown"),
    ({"surface": float("nan"), "tracktype": "grade1"}, "paved"),
])
def test_surface_group(tags, expected):
    assert surface.surface_group(tags, RULES) == expected


def test_technicality():
    rough = {"highway": "path", "sac_scale": "demanding_mountain_hiking", "surface": "rock"}
    assert surface.technicality(rough, "technical singletrack", "rocky", 5, RULES) == 2
    assert surface.technicality(rough, "technical singletrack", "rocky", -20, RULES) == 3
    assert surface.technicality(rough, "technical singletrack", "rocky", -30, RULES) == 4
    assert surface.technicality({"highway": "residential"}, "road", "paved", 0, RULES) == 0
    alpine = {"highway": "path", "sac_scale": "difficult_alpine_hiking"}
    assert surface.technicality(alpine, "technical singletrack", "unknown", -40, RULES) == 5


def fake_reply(points_way):
    """A trace_attributes reply that puts point i on way points_way[i] (None = unmatched)."""
    ways = [w for w in dict.fromkeys(points_way) if w is not None]
    edges = [{"way_id": w, "use": "footway", "surface": "path"} for w in ways]
    matched = [{"type": "unmatched"} if w is None else
               {"type": "matched", "edge_index": ways.index(w)} for w in points_way]
    return {"edges": edges, "matched_points": matched}


def test_match_chunks_and_unmatched(monkeypatch):
    pts = pd.DataFrame({"lat": np.linspace(45, 45.01, 9), "lon": 6.0})
    sent = []

    def post(url, body):
        sent.append(body)
        n = len(body["shape"])
        return fake_reply([None if i == 0 else 10 for i in range(n)])

    monkeypatch.setattr(surface, "CHUNK_POINTS", 4)
    monkeypatch.setattr(surface, "_post", post)
    m = surface.match(pts, "http://x")
    assert [len(b["shape"]) for b in sent] == [4, 4]   # the last single point is not sent
    assert sent[0]["costing_options"]["pedestrian"]["max_hiking_difficulty"] == 6
    assert list(m["match_type"][:4]) == ["unmatched", "matched", "matched", "matched"]
    assert m["way_id"].iloc[1] == 10 and m["way_id"].iloc[0] is None
    assert m["match_type"].iloc[8] == "unmatched"


def test_valhalla_unreachable_is_a_valhalla_error():
    with pytest.raises(surface.ValhallaError):
        surface._post("http://127.0.0.1:9", {"shape": []})


def _cfg_with_tags(cfg, tags_file):
    return dataclasses.replace(cfg, osm_way_tags=tags_file, valhalla_url="http://fake")


def test_analyze_with_surface(cfg, tags_file, monkeypatch):
    # Flat 500 m on a road, the climb on a track, the descent on a rocky T3 path, flat on road.
    track = line_track(hill(n_up=100, n_down=100, grade=0.15))

    def post(url, body):
        n = len(body["shape"])
        ways = [13] * 50 + [11] * 100 + [10] * 100 + [13] * 50
        return fake_reply((ways + [13] * n)[:n])

    monkeypatch.setattr(surface, "_post", post)
    a = analyze_mod.analyze(track, dem="none", cfg=_cfg_with_tags(cfg, tags_file))
    secs = a.sections.set_index("type")
    assert secs.loc["climb", "main_type"] == "track"
    assert secs.loc["descent", "main_type"] == "technical singletrack"
    assert bool(secs.loc["descent", "technical_descent"]) is True
    assert bool(secs.loc["climb", "technical_descent"]) is False
    sf = a.summary["surface"]
    assert sf["type_km"]["road"] == pytest.approx(1.0, abs=0.05)
    assert sf["surface_km"]["rocky"] == pytest.approx(1.0, abs=0.05)
    assert sf["surface_coverage"] == pytest.approx(1.0, abs=0.01)
    text = analyze_mod.report(a)
    assert "Trail type: road" in text and "TECHNICAL DESCENT" in text
    assert "OpenStreetMap" in a.attribution


def test_unknown_stays_unknown(cfg, tags_file, monkeypatch):
    track = line_track(hill())
    monkeypatch.setattr(surface, "_post",
                        lambda url, body: fake_reply([None] * len(body["shape"])))
    a = analyze_mod.analyze(track, dem="none", cfg=_cfg_with_tags(cfg, tags_file))
    assert a.summary["surface"]["type_km"]["unknown"] == pytest.approx(3.0, abs=0.05)
    assert any("matched an OSM way" in n for n in a.notes)
    assert set(a.sections["main_type"]) == {"unknown"}


def test_surface_skipped_with_a_note(cfg, tags_file, tmp_path, monkeypatch):
    track = line_track(hill())
    a = analyze_mod.analyze(track, dem="none", cfg=cfg)          # no tags file
    assert "surface" not in a.summary and any("osm-tags" in n for n in a.notes)

    def down(url, body):
        raise surface.ValhallaError("Valhalla not reachable at http://fake")

    monkeypatch.setattr(surface, "_post", down)
    a = analyze_mod.analyze(track, dem="none", cfg=_cfg_with_tags(cfg, tags_file))
    assert "surface" not in a.summary and any("not reachable" in n for n in a.notes)
    assert "Not yet in this version" in analyze_mod.report(a)


def test_plot_with_surface_strip(cfg, tags_file, tmp_path, monkeypatch):
    track = line_track(hill())
    monkeypatch.setattr(surface, "_post", lambda url, body: fake_reply(
        ([13] * 50 + [None] * 50 + [10] * 400)[:len(body["shape"])]))
    a = analyze_mod.analyze(track, dem="none", cfg=_cfg_with_tags(cfg, tags_file))
    files = analyze_mod.save(a, tmp_path / "o", cfg=cfg)
    assert files["profile"].stat().st_size > 10_000


def test_config_routes_section(tmp_path):
    from myrun.config import ConfigError, load_config
    path = tmp_path / "c.yaml"
    path.write_text("strava_db: /x.db\nroutes:\n  valhalla_url: http://h:8002/\n"
                    "  osm_way_tags: ~/t.parquet\n")
    c = load_config(path)
    assert c.valhalla_url == "http://h:8002" and c.osm_way_tags.name == "t.parquet"
    path.write_text("strava_db: /x.db\nroutes:\n  valhala_url: x\n")
    with pytest.raises(ConfigError):
        load_config(path)
