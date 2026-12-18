"""Terrain learned from your runs, and your own trail notes."""

import numpy as np
import pandas as pd
import pytest

from myrun.routes import analyze as analyze_mod
from myrun.routes import plan, terrain, tools, trailnotes
from tests.test_routes import hill, line_track


@pytest.fixture(autouse=True)
def no_dem(monkeypatch):
    monkeypatch.setattr(analyze_mod.dem_mod, "get_source", lambda name, cache_dir: None)


def _steps(activity, slow_way=None, factor=1.0, pace=0.3):
    """A flat 6 km run: 2.5 km on way 1, 1 km on way 2, 2.5 km on way 3; `slow_way` is run
    `factor` times slower."""
    way = np.repeat([1, 2, 3], [250, 100, 250])
    n = len(way)
    secs = np.full(n, 10 * pace)
    if slow_way is not None:
        secs[way == slow_way] *= factor
    return pd.DataFrame({"m": 10.0, "secs": secs, "grade_pct": 0.0, "way": way,
                         "cell": way * 10, "activity_id": activity})


def test_learn_finds_the_slow_place():
    steps = pd.concat([_steps("a", 2, 1.5), _steps("b", 2, 1.4, pace=0.25), _steps("c")])
    curve, table = terrain.learn(steps)
    assert curve.loc[0.0] == pytest.approx(1.0, abs=0.05)
    t = table.set_index("way")
    assert t.loc[2, "factor"] > 1.25 and t.loc[2, "runs"] == 3
    assert abs(t.loc[1, "factor"] - 1) < 0.1 and abs(t.loc[3, "factor"] - 1) < 0.1


def test_grade_curve_is_personal():
    rows = []
    for g, rel in ((-10, 0.85), (0, 1.0), (10, 1.5)):
        rows.append(pd.DataFrame({"m": 10.0, "secs": 3.0 * rel, "grade_pct": float(g), "way": 1,
                                  "cell": 1, "activity_id": "a"}, index=range(100)))
    curve = terrain.grade_curve(pd.concat(rows, ignore_index=True))
    assert curve.loc[10.0] == pytest.approx(1.5, abs=0.15)
    assert curve.loc[-10.0] == pytest.approx(0.85, abs=0.1)


def test_route_factors_sections_and_stretches():
    lat = np.full(300, 41.5)
    lon = 2.0 + np.arange(300) * 0.00012          # ~10 m steps east
    points = pd.DataFrame({"dist_m": np.arange(300) * 10.0, "lat": lat, "lon": lon,
                           "way_id": 7})
    w, c = terrain.place_keys(lat, lon, points["way_id"])
    cells = np.unique(c)
    slow = set(cells[3:5])                          # ~200 m in the middle
    learned = pd.DataFrame({"way": 7, "cell": cells,
                            "factor": [1.4 if x in slow else 1.0 for x in cells],
                            "runs": 3, "m": 100.0})
    f = terrain.point_factors(points, learned)
    assert f["factor"].notna().all() and (f["runs"] == 3).all()
    # The same place without the way (an old analysis, a GPX off the map): by cell.
    f2 = terrain.point_factors(points.drop(columns="way_id"), learned)
    assert np.allclose(f2["factor"], f["factor"])
    # Places seen in too few runs are not used.
    assert terrain.point_factors(points, learned.assign(runs=2))["factor"].isna().all()
    # Another way in the same cells (a road beside the path) does not take the path's factor.
    assert terrain.point_factors(points.assign(way_id=8), learned)["factor"].isna().all()
    secs = pd.DataFrame({"from_km": [0.0, 1.5], "to_km": [1.5, 3.0]})
    st = terrain.section_terrain(points, secs, f)
    assert st["known"].tolist() == [1.0, 1.0] and st["slower_pct"].max() > 3
    stretches = terrain.slow_stretches(points, f)
    assert len(stretches) == 1 and stretches[0]["slower_pct"] > 15
    assert 0.2 < stretches[0]["from_km"] < stretches[0]["to_km"] < 0.8
    assert terrain.slow_stretches(points, f.assign(factor=np.nan)) == []


def test_run_steps_needs_times():
    points = pd.DataFrame({"dist_m": np.arange(200) * 10.0, "lat": 41.5, "lon": 2.0,
                           "ele": 100.0, "time_s": np.nan})
    assert terrain.run_steps(points, 10.0) is None
    points["time_s"] = np.arange(200) * 3.0
    steps = terrain.run_steps(points, 10.0)
    assert len(steps) == 199 and (steps["way"] == 0).all()
    points["time_s"] = np.arange(200) * 1.0          # 1 min/km for 2 km: not running
    assert terrain.run_steps(points, 10.0) is None


def test_plan_weights_legs_by_terrain():
    points = pd.DataFrame({"dist_m": np.arange(201) * 10.0, "ele": 0.0})
    factors = np.where(np.arange(201) > 100, 1.5, np.nan)
    legs = plan.legs(points, [{"name": "Half", "km": 1.0}], 3600, factors)
    assert legs["terrain_pct"].iloc[0] == 0 and legs["terrain_pct"].iloc[1] == pytest.approx(50, abs=1)
    assert legs["leg_s"].iloc[1] == pytest.approx(1.5 * legs["leg_s"].iloc[0], rel=0.02)
    plain = plan.legs(points, [{"name": "Half", "km": 1.0}], 3600)
    assert "terrain_pct" not in plain and plain["leg_s"].iloc[0] == pytest.approx(1800, rel=0.02)


def test_parse_tags():
    assert trailnotes.parse_tags("Loose rocks, narrow, overgrown in summer") == \
        ["rocks", "loose", "narrow", "overgrown", "season"]
    assert trailnotes.parse_tags("Molt fang i arrels, camí estret") == ["roots", "mud", "narrow"]
    assert trailnotes.parse_tags("solid gate") == []          # 'sol', 'gat' only as whole words


def _save(cfg, name):
    a = analyze_mod.analyze(line_track(hill(), name=name), dem="none", surface=False, cfg=cfg)
    return analyze_mod.save(a, cfg=cfg, plot=False)["sections"].parent.name


def test_notes_follow_the_place(cfg):
    folder = _save(cfg, "Big Hill")
    note = trailnotes.add(cfg, folder, 1.0, 1.5, "roots and stones")
    assert note["tags"] == ["rocks", "roots"] and note["points"]
    stored = analyze_mod.store.load(folder, cfg)
    hits = trailnotes.on_route(stored.points, trailnotes.load_all(cfg))
    assert len(hits) == 1 and hits[0]["from_km"] == pytest.approx(1.0, abs=0.05)
    assert hits[0]["to_km"] == pytest.approx(1.5, abs=0.05)
    # The same path run the other way: the note is at the other end.
    back = stored.points.iloc[::-1].reset_index(drop=True)
    back["dist_m"] = stored.points["dist_m"].to_numpy()
    total = stored.points["dist_m"].iat[-1] / 1000
    hit = trailnotes.on_route(back, trailnotes.load_all(cfg))[0]
    assert hit["from_km"] == pytest.approx(total - 1.5, abs=0.05)
    # A path 100 m east never matches.
    away = stored.points.assign(lon=stored.points["lon"] + 0.0012)
    assert trailnotes.on_route(away, trailnotes.load_all(cfg)) == []
    # In the chat tools and the report.
    assert "roots and stones" in tools.notes_text(cfg) and "km 1.0-1.5" in tools.notes_text(cfg, folder)
    assert "Your note, km 1.0-1.5: roots and stones" in tools.show_text(cfg, folder)
    assert "Deleted note" in tools.note_delete_text(cfg, note["id"])
    assert trailnotes.load_all(cfg) == []
    with pytest.raises(ValueError, match="no trail note"):
        trailnotes.delete(cfg, note["id"])


def test_note_validation(cfg):
    folder = _save(cfg, "Big Hill")
    with pytest.raises(ValueError, match="empty"):
        trailnotes.add(cfg, folder, 1, 2, "  ")
    with pytest.raises(ValueError, match="too short"):
        trailnotes.add(cfg, folder, 50, 60, "far away")
    text = tools.note_add_text(cfg, "big", 2, 1, "sand")      # reversed range is fine
    assert "km 1-2" in text and "Tags: sand" in text


def test_show_without_learning(cfg):
    folder = _save(cfg, "Big Hill")
    assert "Not learned yet from your runs" in tools.show_text(cfg, folder)


def test_learn_is_not_biased_by_noise_and_skips_crossings():
    rng = np.random.default_rng(1)
    runs = []
    for i in range(5):
        s = _steps(f"r{i}")
        s["secs"] = s["secs"] * rng.lognormal(0, 0.3, len(s))     # GPS noise, skewed
        runs.append(s)
    _, table = terrain.learn(pd.concat(runs))
    assert table["factor"].between(0.93, 1.07).all()
    crossing = _steps("x").iloc[:4].assign(way=9, cell=90)          # 40 m on way 9
    _, table = terrain.learn(pd.concat(runs + [crossing]))
    assert 9 not in set(table["way"])


def test_note_ignores_a_crossing_without_ways(cfg):
    folder = _save(cfg, "Big Hill")
    trailnotes.add(cfg, folder, 1.0, 2.0, "rocks")
    pts = analyze_mod.store.load(folder, cfg).points
    mid = pts.iloc[150]
    n = 60                                    # a path due east crossing the note's middle
    cross = pd.DataFrame({"dist_m": np.arange(n) * 10.0, "lat": mid["lat"],
                          "lon": mid["lon"] + (np.arange(n) - n // 2) * 0.00012})
    assert trailnotes.on_route(cross, trailnotes.load_all(cfg)) == []


def test_learn_lock(cfg):
    with terrain.locked(cfg, wait=False):
        with pytest.raises(terrain.Busy):
            terrain.collect(cfg)
