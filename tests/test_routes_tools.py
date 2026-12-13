"""The plain-text route tools behind the MCP tools: list, show, races."""

import pandas as pd
import pytest

from myrun.routes import analyze as analyze_mod
from myrun.routes import store, tools
from myrun.routes.track import Track
from tests.test_routes import hill, line_track


@pytest.fixture(autouse=True)
def no_dem(monkeypatch):
    monkeypatch.setattr(analyze_mod.dem_mod, "get_source", lambda name, cache_dir: None)


def _save(cfg, name, activity=None):
    t = line_track(hill(), name=name)
    if activity:
        t = Track(name, f"activity:activity-{activity}", t.lat, t.lon, t.ele)
    a = analyze_mod.analyze(t, dem="none", surface=False, cfg=cfg)
    return analyze_mod.save(a, cfg=cfg, plot=False)["sections"].parent.name


RACES = pd.DataFrame({"name": ["Hill race ", "Old race", "Hill race "],
                      "date": pd.to_datetime(["2026-05-01", "2020-01-01", "2026-05-01"]),
                      "type": ["trail", "road", "trail"], "distance_km": [3.0, 10.0, 3.0],
                      "elevation_m": [100.0, 0.0, 100.0], "rank_pct": [20.0, 10.0, 20.0],
                      "official_time_s": [1200.0, 2400.0, 1200.0]})


def test_list_and_resolve(cfg):
    gpx_folder = _save(cfg, "Big Hill")
    act_folder = _save(cfg, "Morning Run", activity="42")
    text = tools.list_text(cfg)
    assert "2 saved route analyses" in text and f"[id {gpx_folder}]" in text
    assert "activity 42" in text and "GPX" in text and "nan" not in text
    assert "Big Hill" in tools.list_text(cfg, "big") and "Morning" not in tools.list_text(cfg, "big")
    assert tools.resolve(gpx_folder, cfg) == gpx_folder
    assert tools.resolve("42", cfg) == act_folder
    assert tools.resolve("activity-42", cfg) == act_folder
    assert tools.resolve("big", cfg) == gpx_folder
    with pytest.raises(ValueError, match="no analysis yet"):
        tools.resolve("99", cfg)
    with pytest.raises(ValueError, match="no saved analysis"):
        tools.resolve("nothing", cfg)


def test_show_with_plan_and_link(cfg, monkeypatch):
    monkeypatch.setattr(tools, "read_races", lambda c: (RACES, None))
    folder = _save(cfg, "Big Hill")
    text = tools.show_text(cfg, folder, marks="1.5 Top", target="0:30")
    assert "Route: Big Hill" in text
    assert "Race plan for 0:30" in text and "Start -> Top" in text and "arrive 0:30" in text
    assert tools.link(folder, cfg) in text and "Analysis page (id" in text
    url_cfg = cfg.__class__(**{**cfg.__dict__, "dashboard_url": "http://dash"})
    assert tools.link(folder, url_cfg) == f"http://dash/Analysis?a={folder}"
    assert "could not read" in tools.show_text(cfg, folder, target="soon")


def test_races_analyzes_missing_and_reports(cfg, monkeypatch):
    monkeypatch.setattr(tools, "read_races", lambda c: (RACES, None))
    monkeypatch.setattr(tools, "race_activity",
                        lambda conn, day: "7" if day == pd.Timestamp("2026-05-01") else None)
    calls = []

    def fake_run(*, activity, cfg, origin, **kw):
        calls.append(activity)
        return None, _save(cfg, "Hill race", activity=activity)

    monkeypatch.setattr(analyze_mod, "run", fake_run)
    text = tools.races_text(cfg, analyze_max=0)
    assert "2 races" in text and "(no analysis yet)" in text and "(no GPS run that day)" in text
    assert "call route_races again" in text and calls == []
    text = tools.races_text(cfg, analyze_max=3)
    assert calls == ["7"] and "Analyzed 1 race(s) now." in text
    assert "top 20 %" in text and "time 0:20" in text and "/km-effort" in text
    tools.races_text(cfg, analyze_max=3)
    assert calls == ["7"]                                   # not analyzed twice
    assert "Old race" not in tools.races_text(cfg, kind="trail")
