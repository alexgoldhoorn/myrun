"""Sun, shade and weather along a route; the extra OSM roughness tags."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from myrun.routes import analyze as analyze_mod
from myrun.routes import conditions as C
from myrun.routes import osm, plan, surface, tools
from tests.test_routes import hill, line_track


def test_sun_position():
    el, az = C.sun_position(np.array(["2026-06-21T12:00"], dtype="datetime64[m]"), 41.39, 2.17)
    assert el[0] == pytest.approx(72.0, abs=0.5) and az[0] == pytest.approx(185, abs=3)
    el, az = C.sun_position(np.array(["2026-12-21T07:30", "2026-12-21T23:00"], dtype="datetime64[m]"),
                            41.39, 2.17)
    assert 0 < el[0] < 10 and 110 < az[0] < 135           # winter sunrise, south-east
    assert el[1] < -40                                    # midnight


def test_terrain_blocks_a_low_sun():
    def ridge(lat, lon):                                  # 100 m higher from 150 m south on
        return np.where(np.asarray(lat) < 41.5 - 150 / 111_320, 200.0, 100.0)
    lat, lon, ele = np.array([41.5]), np.array([2.0]), np.array([100.0])
    assert C.terrain_blocks_sun(ridge, lat, lon, ele, np.array([15.0]), np.array([180.0]))[0]
    assert not C.terrain_blocks_sun(ridge, lat, lon, ele, np.array([60.0]), np.array([180.0]))[0]
    assert not C.terrain_blocks_sun(ridge, lat, lon, ele, np.array([15.0]), np.array([0.0]))[0]


def test_land_cover_from_a_tile(tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    grid = np.full((100, 100), 30, dtype=np.uint8)        # grass ...
    grid[:, 50:] = 10                                     # ... and trees east of 2.00045
    path = tmp_path / "t.tif"
    with rasterio.open(path, "w", driver="GTiff", height=100, width=100, count=1, dtype="uint8",
                       crs="EPSG:4326", transform=from_origin(2.0, 41.501, 0.000009, 0.000009)) as dst:
        dst.write(grid, 1)
    monkeypatch.setattr(C, "cached_download", lambda url, p, what: path)
    lc = C.land_cover([41.5005, 41.5005], [2.0001, 2.0008], tmp_path)
    assert lc["land"].tolist() == ["grass", "trees"]
    assert lc["trees"].tolist() == [0.0, 1.0]


def _fake_weather(monkeypatch, calls):
    def get(url, cache, ttl):
        calls.append(url)
        hours = pd.date_range("2027-01-01", periods=24 * 40, freq="h").strftime("%Y-%m-%dT%H:%M")
        def place(t):
            return {"timezone": "Europe/Madrid", "hourly": {"time": list(hours), "temperature_2m": [t] * len(hours),
                               "apparent_temperature": [t + 5] * len(hours),
                               "wind_speed_10m": [10.0] * len(hours), "wind_gusts_10m": [20.0] * len(hours),
                               "cloud_cover": [0.0] * len(hours), "precipitation": [0.0] * len(hours),
                               "relative_humidity_2m": [50.0] * len(hours),
                               "precipitation_probability": [5.0] * len(hours)}}
        return [place(25.0), place(20.0)]                 # warm low point, cooler high point
    monkeypatch.setattr(C, "_get_json", get)


def test_weather_source_by_date(monkeypatch):
    calls = []
    _fake_weather(monkeypatch, calls)
    places = [(41.5, 2.0, 100.0), (41.6, 2.1, 600.0)]
    today = date(2027, 1, 10)
    assert C.weather(places, date(2027, 1, 12), today=today)[1] == "forecast"
    assert "api.open-meteo.com/v1/forecast" in calls[-1]
    assert C.weather(places, date(2027, 1, 1), today=today)[1] == "reanalysis (ERA5)"
    frames, source, tz = C.weather(places, date(2027, 3, 1), today=today)
    assert source.startswith("typical") and len(calls) == 2 + 5 and tz == "Europe/Madrid"
    assert source.endswith("2022-2026")
    # A race over a year ahead: only years the archive has in full (not 2027-03, after today).
    calls.clear()
    _, source, _ = C.weather(places, date(2028, 3, 10), today=today)
    assert source.endswith("2022-2026")
    assert all("start_date=2027" not in c for c in calls)
    assert all("archive" in c for c in calls)
    assert "latitude=41.50%2C41.60" in calls[0] and "elevation=100%2C600" in calls[0]


def test_conditions_along_a_route(monkeypatch, tmp_path):
    calls = []
    _fake_weather(monkeypatch, calls)
    n = 300
    points = pd.DataFrame({"dist_m": np.arange(n) * 10.0, "lat": 41.5 + np.arange(n) * 0.00009,
                           "lon": 2.0, "ele": np.linspace(100, 600, n)})
    trees = np.where(np.arange(n) < n // 2, 1.0, 0.0)
    monkeypatch.setattr(C, "land_cover", lambda lat, lon, cache: pd.DataFrame(
        {"land": np.where(trees > 0, "trees", "grass"), "trees": trees}))
    arr = plan.arrival_s(points, 3600)
    assert arr[0] == 0 and arr[-1] == pytest.approx(3600) and (np.diff(arr) > 0).all()
    cond, info = C.conditions(points, arr, datetime(2027, 1, 12, 12, 0), cache_dir=tmp_path,
                              today=date(2027, 1, 10))
    assert info["weather_source"] == "forecast" and info["notes"] == []
    assert cond["temp_c"].iloc[0] == pytest.approx(25) and cond["temp_c"].iloc[-1] == pytest.approx(20)
    assert not cond["in_sun"].iloc[: n // 2].any() and cond["in_sun"].iloc[n // 2:].all()
    legs = plan.legs(points, [{"name": "Half", "km": 1.5}], 3600)
    lc = C.leg_conditions(points, cond, legs)
    assert lc["sun_pct"].round().tolist() == [1.0, 100.0]
    assert lc["flag"].tolist() == ["", "hot and exposed"]   # feels 25-28 °C, no cloud, in sun
    s = C.summary(cond)
    assert s["trees_pct"] == pytest.approx(50) and s["start"]["time"] == "12:00"
    # No network for the weather: a note, and the rest still there.
    monkeypatch.setattr(C, "_get_json", lambda *a: (_ for _ in ()).throw(C.WeatherError("offline")))
    cond, info = C.conditions(points, arr, datetime(2027, 1, 12, 12, 0), cache_dir=tmp_path)
    assert "weather unavailable: offline" in info["notes"][0] and cond["temp_c"].isna().all()
    assert any("machine's time zone" in n for n in info["notes"])
    # No heights at all: a note, not a crash.
    cond, info = C.conditions(points.assign(ele=np.nan), arr, datetime(2027, 1, 12, 12, 0),
                              cache_dir=tmp_path)
    assert any("no heights" in n for n in info["notes"])


def test_sun_uses_the_routes_time_zone():
    local = pd.Series(pd.to_datetime(["2026-12-21 08:00"]))
    # Tenerife is an hour behind Madrid: at 08:00 Canary time the sun is up there.
    utc = C.to_utc(local, "Atlantic/Canary")
    assert utc.iloc[0] == pd.Timestamp("2026-12-21 08:00")
    el, _ = C.sun_position(utc.to_numpy(), 28.3, -16.5)
    assert el[0] < 1                       # sunrise is ~08:00 there in December
    utc = C.to_utc(pd.Series(pd.to_datetime(["2026-07-01 10:00"])), "Europe/Madrid")
    assert utc.iloc[0] == pd.Timestamp("2026-07-01 08:00")     # summer time
    # The repeated autumn hour and the skipped spring hour do not raise.
    C.to_utc(pd.Series(pd.to_datetime(["2026-10-25 02:30", "2026-03-29 02:30"])), "Europe/Madrid")


def test_parse_start():
    today = date(2027, 1, 10)
    assert C.parse_start("2027-03-14 08:30", today) == datetime(2027, 3, 14, 8, 30)
    assert C.parse_start("2027-03-14", today) == datetime(2027, 3, 14, 9, 0)
    assert C.parse_start("tomorrow 7h45", today) == datetime(2027, 1, 11, 7, 45)
    assert C.parse_start("14/3/2027 9.15", today) == datetime(2027, 3, 14, 9, 15)
    assert C.parse_start("", today) is None
    with pytest.raises(ValueError):
        C.parse_start("next sunday", today)
    with pytest.raises(ValueError):
        C.parse_start("2027-03-14 25:00", today)


def test_show_with_start(cfg, monkeypatch):
    monkeypatch.setattr(analyze_mod.dem_mod, "get_source", lambda name, cache_dir: None)
    monkeypatch.setattr(tools, "read_races", lambda c: (None, None))
    _fake_weather(monkeypatch, [])
    monkeypatch.setattr(C, "land_cover", lambda lat, lon, cache: pd.DataFrame(
        {"land": "trees", "trees": np.ones(len(lat))}))
    a = analyze_mod.analyze(line_track(hill(), name="Big Hill"), dem="none", surface=False, cfg=cfg)
    folder = analyze_mod.save(a, cfg=cfg, plot=False)["sections"].parent.name
    text = tools.show_text(cfg, folder, marks="1.5 Top", target="0:30", start="2027-01-12 10:00")
    assert "Sun, shade and weather (planned: start Tue 12 Jan 2027 10:00" in text
    assert "Under trees 100 %" in text and "sun 0 %" in text
    assert "give a start" in tools.show_text(cfg, folder)
    with pytest.raises(ValueError, match="could not read the start"):
        tools.show_text(cfg, folder, start="soonish")


def test_osm_roughness_tags(tmp_path):
    rules = surface.load_rules()
    tags = {"highway": "path", "smoothness": "very_bad"}
    assert surface.trail_type(tags, rules) == "technical singletrack"
    assert surface.technicality(tags, "technical singletrack", "unknown", 0, rules) == 2
    assert surface.technicality({"highway": "path", "overgrown": "heavy"}, "singletrack",
                                "unknown", 0, rules) == 2
    assert surface.technicality({"highway": "path", "informal": "yes"}, "track", "unknown", 0, rules) == 1
    # A tags file extracted before informal/overgrown were kept still loads.
    old = pd.DataFrame({"way_id": [1], **{t: [None] for t in osm.TAGS if t not in ("informal", "overgrown")}})
    old["highway"] = "path"
    old.to_parquet(tmp_path / "w.parquet")
    got = osm.load_way_tags(tmp_path / "w.parquet", [1])
    assert got.loc[1, "highway"] == "path" and got.loc[1, "informal"] is None
