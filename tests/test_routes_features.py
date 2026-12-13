"""Effort per section, runs like a route, and the race plan."""

import numpy as np
import pandas as pd
import pytest

from myrun.routes import analyze as analyze_mod
from myrun.routes import effort, plan, similar, store
from myrun.routes.track import Track, clean, from_gpx, resample
from tests.test_routes import hill, line_track, write_gpx


@pytest.fixture(autouse=True)
def no_dem(monkeypatch):
    monkeypatch.setattr(analyze_mod.dem_mod, "get_source", lambda name, cache_dir: None)


def timed_hill(stop_at=None, stop_s=0.0):
    """The test hill with 3 s per 10 m (3.33 m/s) and a HR that rises on the climb; optional
    standstill of `stop_s` at point `stop_at`."""
    t = line_track(hill(), name="Timed hill")
    n = len(t.lat)
    time_s = np.arange(n) * 3.0
    if stop_at is not None:
        time_s[stop_at:] += stop_s
    hr = np.where((np.arange(n) >= 50) & (np.arange(n) < 150), 160.0, 130.0)
    return Track(t.name, "activity:activity-1", t.lat, t.lon, t.ele, time_s, hr)


def test_resample_carries_time_and_hr():
    pts = resample(clean(timed_hill()), 10.0)
    assert "time_s" in pts and "hr" in pts
    assert pts["time_s"].is_monotonic_increasing
    assert pts["hr"].max() == pytest.approx(160)


def test_section_effort_pace_hr_and_climb_rate(cfg):
    a = analyze_mod.analyze(timed_hill(), dem="none", surface=False, cfg=cfg)
    climb = a.sections[a.sections["type"] == "climb"].iloc[0]
    assert climb["pace_min_km"] == pytest.approx(5.0, rel=0.03)         # 3 s per 10 m
    assert climb["avg_hr"] == pytest.approx(160, abs=3)
    # 10 % at 3.33 m/s: 0.333 m up per second = 1200 m/h
    assert climb["vam_m_h"] == pytest.approx(1200, rel=0.1)       # smoothed heights: a bit less
    e = a.summary["effort"]
    assert e["moving_s"] == pytest.approx(e["elapsed_s"], rel=0.01)
    assert e["pace_min_km"] == pytest.approx(5.0, rel=0.03)
    assert "Run: moving" in analyze_mod.report(a) and "m/h" in analyze_mod.report(a)


def test_a_stop_is_not_running(cfg):
    a = analyze_mod.analyze(timed_hill(stop_at=20, stop_s=300.0), dem="none", surface=False,
                            cfg=cfg)
    e = a.summary["effort"]
    assert e["elapsed_s"] - e["moving_s"] > 250            # the 5 minutes mostly left out
    assert e["pace_min_km"] < 5.3


def test_no_times_no_effort(tmp_path, cfg):
    gpx = write_gpx(tmp_path / "h.gpx", line_track(hill(), name="Plain"))
    a = analyze_mod.analyze(from_gpx(gpx), dem="none", surface=False, cfg=cfg)
    assert "effort" not in a.summary and "moving_s" not in a.sections
    assert "Run: moving" not in analyze_mod.report(a)


def test_points_parquet_keeps_time_and_hr(cfg):
    a = analyze_mod.analyze(timed_hill(), dem="none", surface=False, cfg=cfg)
    files = analyze_mod.save(a, cfg=cfg, plot=False)
    pts = pd.read_parquet(files["sections"].parent / store.POINTS)
    assert {"time_s", "hr"} <= set(pts.columns)


# ---- race plan ---------------------------------------------------------------------------

def _points(cfg):
    return analyze_mod.analyze(line_track(hill(), name="P"), dem="none", surface=False,
                               cfg=cfg).points


def test_waypoints_from_gpx_are_placed_on_the_route(tmp_path, cfg):
    import gpxpy.gpx
    t = line_track(hill(), name="With aid")
    path = write_gpx(tmp_path / "w.gpx", t)
    gpx = gpxpy.parse(path.read_text())
    gpx.waypoints.append(gpxpy.gpx.GPXWaypoint(t.lat[100], t.lon[100], name="Aid 1"))
    gpx.waypoints.append(gpxpy.gpx.GPXWaypoint(t.lat[0] + 1.0, t.lon[0], name="Far away"))
    path.write_text(gpx.to_xml())
    a = analyze_mod.analyze(from_gpx(path), dem="none", surface=False, cfg=cfg)
    assert a.summary["waypoints"] == [{"name": "Aid 1", "km": pytest.approx(1.0, abs=0.02)}]
    assert "Waypoints: Aid 1 km 1.0" in analyze_mod.report(a)


def test_parse_marks_and_duration():
    marks = plan.parse_marks("12,5 Aid 1\n5 km - Fountain\n\nnot a mark\n99 beyond", 20)
    assert marks == [{"name": "Fountain", "km": 5.0}, {"name": "Aid 1", "km": 12.5}]
    assert plan.parse_marks(plan.format_marks(marks), 20) == marks
    assert plan.parse_duration("3:15") == 3 * 3600 + 15 * 60
    assert plan.parse_duration("1:02:03") == 3723
    assert plan.parse_duration("90") == 5400
    assert plan.parse_duration("abc") is None and plan.parse_duration("") is None


def test_legs_sum_to_totals_and_target(cfg):
    pts = _points(cfg)
    legs = plan.legs(pts, [{"name": "Top", "km": 1.5}], target_s=3600)
    assert list(legs["to"]) == ["Top", "Finish"]
    assert legs["km"].sum() == pytest.approx(pts["dist_m"].iat[-1] / 1000)
    assert legs["leg_s"].sum() == pytest.approx(3600)
    assert legs["at_time"].iat[-1] == "1:00"
    # the first leg holds the whole climb: more time per km than the descending second
    first, second = legs.iloc[0], legs.iloc[1]
    assert first["d_plus_m"] == pytest.approx(100, abs=3)
    assert first["leg_s"] / first["km"] > second["leg_s"] / second["km"]


def test_legs_without_target_have_no_times(cfg):
    legs = plan.legs(_points(cfg), [])
    assert len(legs) == 1 and "leg_time" not in legs


# ---- runs and races like a route ---------------------------------------------------------

def _acts():
    today = pd.Timestamp.now()
    return pd.DataFrame({
        "activity_id": ["activity-1", "activity-2", "activity-3", "activity-4", "activity-5"],
        "name": ["close", "close old", "flat", "short", "road"],
        "sport": ["TrailRun", "TrailRun", "TrailRun", "TrailRun", "Run"],
        "start": [today - pd.Timedelta(days=30), today - pd.Timedelta(days=3000),
                  today - pd.Timedelta(days=30), today - pd.Timedelta(days=30), today],
        "distance_km": [20.0, 20.0, 20.0, 2.0, 20.0],
        "elevation_m": [800.0, 800.0, 50.0, 80.0, 800.0],
        "duration_min": [180.0, 170.0, 110.0, 15.0, 120.0],
    })


def test_runs_like_ranks_by_distance_climb_and_age():
    df = similar.runs_like(_acts(), 21.0, 850.0)
    assert list(df["name"])[:3] == ["close", "close old", "flat"]    # short and road left out
    assert "activity-5" not in set(df["activity_id"])
    assert similar.runs_like(_acts(), 21, 850, exclude_id="1")["name"].iloc[0] == "close old"


def test_estimate_scales_pace_per_km_effort():
    df = similar.runs_like(_acts(), 20.0, 800.0).head(2)          # both 180/170 min at 28 km-effort
    fast, mid, slow = similar.estimate(df, 20.0, 800.0)
    assert fast <= mid <= slow
    assert mid == pytest.approx(175 * 60, rel=0.02)
    assert similar.estimate(df.head(1), 20, 800) is None


def test_races_like_uses_official_time_and_skips_the_same_day():
    races = pd.DataFrame({"name": ["Race A ", "Race A ", "Race B"],
                          "date": pd.to_datetime(["2026-09-12", "2026-09-12", "2025-05-01"]),
                          "distance_km": [16.0, 16.0, 30.0], "elevation_m": [700.0, 700.0, 1500.0],
                          "official_time_s": [6834.0, 6834.0, 14000.0]})
    df = similar.races_like(races, 16.0, 700.0)
    assert list(df["name"]) == ["Race A", "Race B"]                 # duplicate row dropped
    assert list(similar.races_like(races, 16, 700, skip_day="2026-09-12")["name"]) == ["Race B"]
    assert similar.races_like(None, 16, 700).empty
    assert similar.races_like(races.drop(columns="official_time_s"), 16, 700).empty
