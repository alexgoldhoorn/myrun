"""Route analyzer, phase 1: synthetic routes only, no network (DEM sources are faked)."""

import numpy as np
import pandas as pd
import pytest

from myrun.routes import analyze as analyze_mod
from myrun.routes import dem as dem_mod
from myrun.routes.__main__ import main
from myrun.routes.profile import climb_totals, section_labels, sections, smooth
from myrun.routes.track import Track, TrackError, clean, from_gpx, haversine_m, resample

LAT0, LON0 = 45.0, 6.0
M_PER_DEG_LAT = 111_195.0


def line_track(heights, step_m=10.0, name="test", times=True):
    """A track due north with one point every step_m and the given heights."""
    n = len(heights)
    lat = LAT0 + np.arange(n) * step_m / M_PER_DEG_LAT
    lon = np.full(n, LON0)
    time_s = np.arange(n) * 3.0 if times else None      # ~3.3 m/s
    return Track(name, "test", lat, lon, np.asarray(heights, float), time_s)


def hill(n_up=100, n_down=100, step_m=10.0, grade=0.10):
    """Flat 500 m, climb n_up steps at grade, descend n_down steps, flat 500 m."""
    flat = [100.0] * 50
    up = [100.0 + grade * step_m * i for i in range(1, n_up + 1)]
    top = up[-1]
    down = [top - grade * step_m * i for i in range(1, n_down + 1)]
    return flat + up + down + [down[-1]] * 50


def write_gpx(path, track):
    import gpxpy.gpx
    gpx = gpxpy.gpx.GPX()
    t = gpxpy.gpx.GPXTrack(name=track.name)
    seg = gpxpy.gpx.GPXTrackSegment()
    for la, lo, el in zip(track.lat, track.lon, track.ele):
        seg.points.append(gpxpy.gpx.GPXTrackPoint(la, lo, elevation=el))
    t.segments.append(seg)
    gpx.tracks.append(t)
    path.write_text(gpx.to_xml())
    return path


class FakeDem:
    name = "fake-dem"
    attribution = "fake"

    def __init__(self, func):
        self.func = func

    def heights(self, lat, lon):
        return self.func(np.asarray(lat), np.asarray(lon))


def test_haversine_one_degree_latitude():
    assert haversine_m(0.0, 0.0, 1.0, 0.0) == pytest.approx(M_PER_DEG_LAT, rel=1e-3)


def test_resample_fixed_step_and_length():
    track = line_track([100.0] * 101, step_m=7.0)             # 700 m
    pts = resample(track, 10.0)
    assert pts["dist_m"].iat[-1] == pytest.approx(700, abs=1)
    assert np.allclose(np.diff(pts["dist_m"])[:-1], 10.0)
    assert pts["ele_raw"].eq(100).all()


def test_resample_rejects_bad_step_and_short_route():
    with pytest.raises(ValueError):
        resample(line_track([1.0] * 50), 1.0)
    with pytest.raises(TrackError):
        resample(line_track([1.0] * 2, step_m=5.0), 10.0)


def test_clean_drops_duplicates_and_fast_jumps():
    t = line_track([100.0] * 20)
    lat = t.lat.copy()
    lat[10] += 0.01                                            # 1.1 km jump in 3 s
    lat = np.insert(lat, 5, lat[5])                            # standstill duplicate
    ele = np.insert(t.ele, 5, 100.0)
    time_s = np.insert(t.time_s, 5, t.time_s[5] + 1)
    cleaned = clean(Track("t", "test", lat, np.full(len(lat), LON0), ele, time_s))
    assert len(cleaned) == 19                                  # duplicate and jump gone


def test_clean_drops_spike_without_timestamps():
    t = line_track([100.0] * 20, times=False)
    lon = t.lon.copy()
    lon[10] += 0.005                                           # ~420 m sideways and back
    cleaned = clean(Track("t", "test", t.lat, lon, t.ele, None))
    assert len(cleaned) == 19


def test_climb_totals_ignores_noise_below_threshold():
    rng = np.random.default_rng(1)
    flat = 100 + rng.uniform(-1, 1, 500)                       # +-1 m jitter
    up, down = climb_totals(flat, threshold_m=3.0)
    assert up < 5 and down < 5
    profile = np.concatenate([np.linspace(100, 200, 100), np.linspace(200, 150, 50)])
    assert climb_totals(profile) == pytest.approx((100, 50))


def test_section_labels_hysteresis():
    step = 10.0
    grade = np.array([0.0] * 30 + [8.0] * 25 + [1.0] * 5 + [8.0] * 25 + [0.0] * 30
                     + [6.0] * 10 + [0.0] * 30)
    labels = section_labels(grade, step)
    # The 50 m break inside the climb does not split it; the 100 m bump is not a climb.
    assert list(labels[30:85]) == ["climb"] * 55
    assert set(labels[115:125]) == {"flat"}


def test_sections_numbers_on_a_hill():
    step = 10.0
    ele = np.array(hill())
    pts = pd.DataFrame({"dist_m": np.arange(len(ele)) * step, "ele": ele})
    secs = sections(pts, step)
    assert list(secs["type"]) == ["flat", "climb", "descent", "flat"]
    climb = secs.iloc[1]
    assert climb["length_km"] == pytest.approx(1.0, abs=0.02)
    assert climb["d_plus_m"] == pytest.approx(100, abs=1)
    assert climb["avg_grade_pct"] == pytest.approx(10, abs=0.5)
    assert climb["up 10-15"] == pytest.approx(1.0, abs=0.02)   # 10 % sits in the 10-15 bin


def test_smooth_bridges_gaps():
    ele = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
    assert np.isfinite(smooth(ele, 10.0, 10.0)).all()


def test_analyze_gpx_recorded_heights(tmp_path, cfg):
    gpx = write_gpx(tmp_path / "hill.gpx", line_track(hill(), name="Test hill"))
    a = analyze_mod.analyze(from_gpx(gpx), dem="none", cfg=cfg)
    assert a.dem_name == "recorded"
    assert a.summary["distance_km"] == pytest.approx(3.0, abs=0.05)
    assert a.summary["d_plus_m"] == pytest.approx(100, abs=3)
    assert a.summary["climbs"] == 1 and a.summary["descents"] == 1
    files = analyze_mod.save(a, tmp_path / "out", cfg=cfg)
    assert all(p.is_file() for p in files.values())
    assert from_gpx(files["gpx"]).ele.max() == pytest.approx(a.points["ele"].max(), abs=0.1)
    text = analyze_mod.report(a)
    import re
    assert int(re.search(r"D\+ (\d+) m", text).group(1)) == pytest.approx(100, abs=3)
    assert "Not yet in this version" in text


def test_analyze_uses_dem_heights(tmp_path, cfg, monkeypatch):
    # The file's heights are flat garbage; the DEM knows the hill.
    track = line_track(hill())
    flat = Track(track.name, "test", track.lat, track.lon, np.full(len(track), 50.0), track.time_s)

    def from_lat(lat, lon):
        return np.interp(lat, track.lat, track.ele)

    monkeypatch.setattr(dem_mod, "get_source", lambda name, cache: FakeDem(from_lat))
    a = analyze_mod.analyze(flat, dem="fake", cfg=cfg)
    assert a.dem_name == "fake-dem"
    assert a.summary["d_plus_m"] == pytest.approx(100, abs=3)
    assert a.summary["d_plus_recorded_m"] == pytest.approx(0, abs=1)


def test_analyze_falls_back_when_dem_sees_buildings(tmp_path, cfg, monkeypatch):
    track = line_track(hill(grade=0.03))                       # gentle road hill, 30 m
    rng = np.random.default_rng(3)

    def city(lat, lon):                                        # +-15 m "buildings"
        return np.interp(lat, track.lat, track.ele) + rng.choice([0.0, 15.0], len(lat))

    monkeypatch.setattr(dem_mod, "get_source", lambda name, cache: FakeDem(city))
    a = analyze_mod.analyze(track, dem="fake", cfg=cfg)
    assert a.dem_name == "recorded"
    assert any("surface model" in n for n in a.notes)


def test_dem_gap_falls_back_to_recorded(cfg, monkeypatch):
    track = line_track(hill())
    monkeypatch.setattr(dem_mod, "get_source",
                        lambda name, cache: FakeDem(lambda la, lo: np.full(len(la), np.nan)))
    a = analyze_mod.analyze(track, dem="fake", cfg=cfg)
    assert a.dem_name == "recorded"
    assert any("covers only" in n for n in a.notes)


def test_bilinear_and_tile_name():
    grid = np.array([[0.0, 10.0], [20.0, 30.0]])
    assert dem_mod._bilinear(grid, np.array([0.5]), np.array([0.5]))[0] == pytest.approx(15)
    assert dem_mod._tile_name(41, 2) == "Copernicus_DSM_COG_10_N41_00_E002_00_DEM"
    assert dem_mod._tile_name(-1, -3) == "Copernicus_DSM_COG_10_S01_00_W003_00_DEM"


def test_unknown_dem_source(tmp_path):
    with pytest.raises(ValueError):
        dem_mod.get_source("nope", tmp_path)
    assert dem_mod.get_source("none", tmp_path) is None


def test_cli_analyze_gpx(tmp_path, cfg, capsys, monkeypatch):
    gpx = write_gpx(tmp_path / "hill.gpx", line_track(hill(), name="CLI hill"))
    monkeypatch.setattr("myrun.routes.__main__.load_config", lambda path=None: cfg)
    code = main(["analyze", "--gpx", str(gpx), "--dem", "none", "--no-plot",
                 "--out", str(tmp_path / "o")])
    assert code == 0
    out = capsys.readouterr().out
    assert "Route: CLI hill" in out and "climb" in out


def test_cli_analyze_missing_file(tmp_path, cfg, capsys, monkeypatch):
    monkeypatch.setattr("myrun.routes.__main__.load_config", lambda path=None: cfg)
    assert main(["analyze", "--gpx", str(tmp_path / "nope.gpx"), "--dem", "none"]) == 1
    assert "error" in capsys.readouterr().err


def test_slug_transliterates():
    assert analyze_mod.slug("Antena Solidària 22k") == "antena-solidaria-22k"
    assert analyze_mod.slug("???") == "route"
