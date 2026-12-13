"""Saved analyses (store), the GPX drop folder (inbox) and the `inbox` command."""

import json

import pandas as pd
import pytest

from myrun.routes import analyze as analyze_mod
from myrun.routes import charts as route_charts
from myrun.routes import inbox, store
from myrun.routes.__main__ import main
from myrun.routes.track import from_gpx
from tests.test_routes import hill, line_track, write_gpx


@pytest.fixture(autouse=True)
def no_dem(monkeypatch):
    """No downloads in tests: the DEM is off, so recorded heights are used."""
    monkeypatch.setattr(analyze_mod.dem_mod, "get_source", lambda name, cache_dir: None)


def _gpx(tmp_path, name="Test hill", file="hill.gpx"):
    return write_gpx(tmp_path / file, line_track(hill(), name=name))


def test_run_writes_meta_points_and_source_copy(tmp_path, cfg):
    gpx = _gpx(tmp_path)
    result, folder = analyze_mod.run(gpx=gpx, cfg=cfg, origin="test")
    out = cfg.cache_dir / "routes" / folder
    meta = json.loads((out / store.META).read_text())
    assert folder == "test-hill"
    assert meta["name"] == "Test hill" and meta["origin"] == "test"
    assert meta["gpx_name"] == "hill.gpx" and meta["activity_id"] is None
    assert meta["summary"]["d_plus_m"] == pytest.approx(100, abs=3)
    assert "Route: Test hill" in meta["report"]
    assert (out / store.SOURCE_GPX).is_file() and (out / store.POINTS).is_file()
    assert set(pd.read_parquet(out / store.POINTS).columns) >= {"dist_m", "lat", "lon", "ele"}


def test_same_name_other_file_gets_its_own_folder_same_file_overwrites(tmp_path, cfg):
    _, first = analyze_mod.run(gpx=_gpx(tmp_path), cfg=cfg)
    (tmp_path / "b").mkdir()
    other = write_gpx(tmp_path / "b" / "hill.gpx", line_track(hill(grade=0.08), name="Test hill"))
    _, second = analyze_mod.run(gpx=other, cfg=cfg)
    _, again = analyze_mod.run(gpx=_gpx(tmp_path), cfg=cfg)
    assert first == "test-hill" and second == "test-hill-2" and again == "test-hill"


def test_list_load_find_delete(tmp_path, cfg):
    analyze_mod.run(gpx=_gpx(tmp_path), cfg=cfg)
    legacy = cfg.cache_dir / "routes" / "old-route"          # written before meta.json existed
    legacy.mkdir()
    (legacy / "sections.csv").write_text("type,from_km\nclimb,0\n")
    (cfg.cache_dir / "routes" / "_uploads").mkdir()
    df = store.list_all(cfg)
    assert set(df["folder"]) == {"test-hill", "old-route"}
    row = df.set_index("folder").loc["test-hill"]
    assert row["distance_km"] == pytest.approx(3.0, abs=0.05)
    stored = store.load("test-hill", cfg)
    assert stored.name == "Test hill" and len(stored.sections) and stored.points is not None
    assert set(stored.files) == {"sections", "gpx", "profile"}
    assert store.rerun_source(stored)["out_dir"] == stored.folder
    assert store.load("old-route", cfg).points is None
    assert store.rerun_source(store.load("old-route", cfg)) is None
    store.delete("old-route", cfg)
    assert list(store.list_all(cfg)["folder"]) == ["test-hill"]


@pytest.mark.parametrize("bad", ["../x", "_uploads", ".hidden", "a/b"])
def test_folder_path_refuses_escapes(cfg, bad):
    with pytest.raises(ValueError):
        store.folder_path(bad, cfg)


def test_rerun_keeps_folder_and_original_name(tmp_path, cfg):
    _, folder = analyze_mod.run(gpx=_gpx(tmp_path, file="my run.gpx"), cfg=cfg)
    stored = store.load(folder, cfg)
    _, again = analyze_mod.run(cfg=cfg, **store.rerun_source(stored))
    assert again == folder
    assert store.load(folder, cfg).meta["gpx_name"] == "my run.gpx"


def test_find_activity_matches_with_or_without_prefix(tmp_path, cfg):
    a = analyze_mod.analyze(from_gpx(_gpx(tmp_path)), dem="none", surface=False, cfg=cfg)
    a.track = a.track.__class__(a.track.name, "activity:activity-42", a.track.lat, a.track.lon,
                                a.track.ele)
    analyze_mod.save(a, cfg=cfg, plot=False)
    assert store.find_activity("42", cfg) == "test-hill-42"
    assert store.find_activity("activity-42", cfg) == "test-hill-42"
    assert store.find_activity("7", cfg) is None


def test_keep_upload_sanitises_name(cfg):
    path = store.keep_upload("../evil name?.GPX", b"<gpx/>", cfg)
    assert path.parent == cfg.cache_dir / "routes" / store.UPLOADS
    assert path.name == "evil name_.GPX"
    assert store.keep_upload("track", b"x", cfg).name == "track.gpx"


def test_inbox_moves_good_and_bad_files(tmp_path, cfg):
    drop = tmp_path / "drop"
    drop.mkdir()
    _gpx(drop, file="good.gpx")
    (drop / "broken.gpx").write_text("not xml")
    (drop / "notes.txt").write_text("x")
    (drop / "00-README.txt").write_text("help")
    (drop / ".partial.gpx").write_text("uploading")
    waiting, ignored = inbox.scan(drop)
    assert [p.name for p in waiting] == ["broken.gpx", "good.gpx"] and ignored == ["notes.txt"]
    results, ignored = inbox.process(drop, cfg)
    by = {r.file: r for r in results}
    assert by["good.gpx"].ok and by["good.gpx"].folder == "test-hill"
    assert by["good.gpx"].moved_to.startswith("done/")
    assert not by["broken.gpx"].ok and by["broken.gpx"].error
    assert len(list((drop / "done").iterdir())) == 1
    assert len(list((drop / "failed").glob("*.gpx"))) == 1
    assert sorted(p.name for p in drop.iterdir() if p.is_file()) == [
        ".partial.gpx", "00-README.txt", "notes.txt"]


def test_inbox_move_never_overwrites(tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    for _ in range(2):
        (drop / "a.gpx").write_text("x")
        inbox._move(drop / "a.gpx", inbox.DONE)
    assert len(list((drop / "done").iterdir())) == 2


def test_cli_inbox_json(tmp_path, cfg, capsys, monkeypatch):
    drop = tmp_path / "drop"
    drop.mkdir()
    _gpx(drop, file="a.gpx")
    monkeypatch.setattr("myrun.routes.__main__.load_config", lambda path=None: cfg)
    assert main(["inbox", "--dir", str(drop), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["results"][0]["ok"] and out["results"][0]["d_plus_m"] == pytest.approx(100, abs=3)


def test_cli_inbox_without_folder(cfg, capsys, monkeypatch):
    monkeypatch.setattr("myrun.routes.__main__.load_config", lambda path=None: cfg)
    assert main(["inbox"]) == 2
    assert "inbox_dir" in capsys.readouterr().err


def test_charts_build(tmp_path, cfg):
    a = analyze_mod.analyze(from_gpx(_gpx(tmp_path)), dem="none", surface=False, cfg=cfg)
    pts = a.points.assign(trail_type=["track"] * 150 + ["singletrack"] * (len(a.points) - 150),
                          surface="dirt")
    prof = route_charts.profile_figure(pts, a.sections)
    assert any(t.name == "singletrack" for t in prof.data)
    for by in ("trail_type", "grade"):
        fig = route_charts.map_figure(pts, by)
        assert len(fig.data) >= 2
    assert route_charts.profile_figure(a.points).data   # no trail types: no strip, still a chart


@pytest.mark.parametrize("n", [251, 252, 255, 256])
def test_binned_any_length(n):
    """grade_pct is one shorter than the points; the last bar must still have a gradient."""
    import numpy as np
    pts = pd.DataFrame({"dist_m": np.arange(n) * 10.0, "lat": 45 + np.arange(n) * 1e-4,
                        "lon": np.full(n, 6.0), "ele": np.linspace(100, 200, n)})
    b = route_charts.binned(pts)
    assert len(b) == len(range(0, n, 5)) and b["grade"].notna().all()


def test_inbox_settle_skips_fresh_files(tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.gpx").write_text("x")
    assert inbox.scan(drop, settle_s=60)[0] == []
    assert len(inbox.scan(drop)[0]) == 1


def test_inbox_claim_lost_to_another_run_is_skipped(tmp_path, cfg):
    drop = tmp_path / "drop"
    drop.mkdir()
    path = _gpx(drop, file="a.gpx")
    claimed = inbox._claim(path)                       # the other run got there first
    assert claimed.parent.name == inbox.CLAIMED and not path.exists()
    assert inbox.process_one(path, cfg) is None
    assert inbox.process(drop, cfg)[0] == []           # hidden while claimed


def test_stale_claim_returns_to_the_folder(tmp_path):
    import time
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.gpx").write_text("x")
    old = time.time() - 2 * inbox.STALE_CLAIM_S             # uploaded long ago
    import os
    os.utime(drop / "a.gpx", (old, old))
    inbox._claim(drop / "a.gpx")
    assert inbox.release_stale(drop) == []                 # a fresh claim is not stale
    assert inbox.release_stale(drop, now=time.time() + inbox.STALE_CLAIM_S + 1) == ["a.gpx"]
    assert (drop / "a.gpx").is_file()


def test_dem_outage_puts_the_file_back_then_gives_up(tmp_path, cfg, monkeypatch):
    import time
    from myrun.routes.dem import DemError

    class Broken:
        name, attribution = "broken", ""

        def heights(self, lat, lon):
            raise DemError("HTTP 503")

    monkeypatch.setattr(analyze_mod.dem_mod, "get_source", lambda name, cache_dir: Broken())
    drop = tmp_path / "drop"
    drop.mkdir()
    _gpx(drop, file="a.gpx")
    [r], _ = inbox.process(drop, cfg)
    assert r.retry and not r.ok and (drop / "a.gpx").is_file()
    assert not (drop / "failed").exists()
    later = time.time() + inbox.RETRY_FOR_S + 60
    monkeypatch.setattr(inbox.time, "time", lambda: later)        # hours later
    [r], _ = inbox.process(drop, cfg)
    assert not r.retry and r.moved_to.startswith("failed/")
    assert "for hours" in (drop / r.moved_to).with_name(
        (drop / r.moved_to).name + ".txt").read_text()


def test_failed_file_gets_a_reason_file(tmp_path, cfg):
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "broken.gpx").write_text("not xml")
    [r], _ = inbox.process(drop, cfg)
    reason = (drop / r.moved_to).with_name((drop / r.moved_to).name + ".txt")
    assert "could not be analyzed" in reason.read_text()


def test_same_gpx_from_another_path_reuses_its_folder(tmp_path, cfg):
    import shutil
    src = _gpx(tmp_path, file="race.gpx")
    _, first = analyze_mod.run(gpx=src, cfg=cfg)
    (tmp_path / "elsewhere").mkdir()
    moved = shutil.copy(src, tmp_path / "elsewhere" / "race.gpx")
    _, again = analyze_mod.run(gpx=moved, cfg=cfg)
    assert again == first


def test_dem_reads_only_a_window_and_matches_bilinear(tmp_path):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from myrun.routes import dem

    d = dem.Copernicus30(tmp_path)
    d.dir.mkdir(parents=True)
    name = dem._tile_name(45, 6)
    grid = np.add.outer(np.arange(100.0), np.arange(100.0)).astype("float32")  # h = row + col
    with rasterio.open(d.dir / f"{name}.tif", "w", driver="GTiff", height=100, width=100, count=1,
                       dtype="float32", crs="EPSG:4326", nodata=-9999,
                       transform=from_origin(6.0, 46.0, 0.01, 0.01)) as out:
        out.write(grid, 1)
    # point at pixel centre (row 10, col 20): lat 46 - 10.5*0.01, lon 6 + 20.5*0.01
    h = d.heights(np.array([45.895, 45.5]), np.array([6.205, 6.5]))
    assert h[0] == pytest.approx(30.0, abs=1e-4)
    assert h[1] == pytest.approx(49.5 + 49.5, abs=1e-3)


def test_cli_reports_dem_failure_without_traceback(tmp_path, cfg, capsys, monkeypatch):
    from myrun.routes.dem import DemError

    class Broken:
        name, attribution = "broken", ""

        def heights(self, lat, lon):
            raise DemError("DEM tile X: HTTP 503")

    monkeypatch.setattr(analyze_mod.dem_mod, "get_source", lambda name, cache_dir: Broken())
    monkeypatch.setattr("myrun.routes.__main__.load_config", lambda path=None: cfg)
    assert main(["analyze", "--gpx", str(_gpx(tmp_path))]) == 1
    assert "HTTP 503" in capsys.readouterr().err


def test_process_leaves_no_empty_claim_folder(tmp_path, cfg):
    from myrun.routes import inbox
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "x.gpx").write_text("not gpx")
    inbox.process(drop, cfg, surface=False, settle_s=0)
    assert not (drop / inbox.CLAIMED).exists()
