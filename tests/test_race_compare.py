"""A plan against races already run: which races, what they are worth, and pace per part."""

import numpy as np
import pandas as pd
import pytest

from myrun.races import compare, planner

TODAY = pd.Timestamp("2026-12-31")


def _races(*rows):
    base = {"status": "done", "type": "road", "elevation_m": np.nan, "activity_id": None}
    return pd.DataFrame([{**base, "id": i, **row, "date": pd.Timestamp(row["date"])}
                         for i, row in enumerate(rows, 1)])


def _stream(km, seconds, n=200):
    return pd.DataFrame({"distance_m": np.linspace(0, km * 1000, n), "time_s": np.linspace(0, seconds, n)})


@pytest.mark.parametrize("one, other, same", [
    ("Nassos 10K (warm-up 16:30, start 17:15)", "Cursa dels Nassos", True),
    ("Mitja de Terrassa", "Mitja Marató de Terrassa 2023", True),
    ("Sant Silvestre del Masnou", "Sant Silvestre Badalona", False),
    ("Mitja de Terrassa", "La Mitja de Granollers", False),
    ("Cursa", "Cursa 10K", False),                       # nothing says which race it is
])
def test_same_race_by_name(one, other, same):
    assert compare.is_same_race(one, other) is same and compare.is_same_race(other, one) is same


def test_scaled_on_the_road_and_in_the_hills():
    assert compare.scaled(2400, 10, None, 10, 50) == 2400
    assert compare.scaled(2400, 10, 0, 10, 100) == pytest.approx(2400 * 1.02)
    assert compare.scaled(1200, 5, None, 10, None) == pytest.approx(1200 * 2 ** 1.06)
    assert compare.scaled(3600, 10, 0, 10, 500, hilly=True) == pytest.approx(5400)
    assert np.isnan(compare.scaled(3600, 10, None, 10, 500, hilly=True))


def test_editions_first_then_the_nearest_distance():
    races = _races(
        {"name": "City Half", "date": "2026-05-01", "distance_km": 21.1, "official_time_s": 5700},
        {"name": "Port 10K", "date": "2026-04-01", "distance_km": 10, "official_time_s": 2500},
        {"name": "Cursa dels Nassos", "date": "2024-12-31", "distance_km": 10, "official_time_s": 2487},
        {"name": "Cursa dels Nassos", "date": "2025-12-31", "distance_km": 10, "official_time_s": 2483},
        {"name": "Old 10K", "date": "2019-04-01", "distance_km": 10, "official_time_s": 2300},
        {"name": "No time", "date": "2026-04-01", "distance_km": 10, "official_time_s": np.nan},
        {"name": "Ahead", "date": "2027-04-01", "distance_km": 10, "official_time_s": np.nan, "status": "planned"})
    found = compare.earlier(races, {"id": 99, "name": "Nassos 10K", "type": "road"}, 10.0)
    assert found["id"].tolist() == [4, 3, 2, 5, 1]
    # the last two editions, then a recent result before an older, faster one
    assert compare.first_choice(found, 10.0, TODAY) == [4, 3, 2]
    other = compare.earlier(races, {"id": 99, "name": "Elsewhere", "type": "road"}, 10.0)
    assert not other["same_race"].any() and compare.first_choice(other, 10.0, TODAY) == [4, 2, 5]


def test_the_race_itself_once_run_comes_first():
    races = _races({"name": "Port 10K", "date": "2026-04-01", "distance_km": 10, "official_time_s": 2500})
    found = compare.earlier(races, {"id": 1, "name": "Port 10K", "type": "road"}, 10.0)
    assert found["same_race"].tolist() == [True]


def test_no_races_run():
    races = _races({"name": "Ahead", "date": "2027-04-01", "distance_km": 10, "official_time_s": np.nan,
                    "status": "planned"})
    found = compare.earlier(races, {"id": 1, "name": "Ahead", "type": "road"}, 10.0)
    assert found.empty and compare.first_choice(found, 10.0, TODAY) == []


def test_a_recording_is_stretched_to_the_result():
    run = compare.recorded(_stream(10.1, 2500), 10.0, 2483)
    paces = compare.part_paces(run, planner.parts(10.0, "Every km"))
    assert len(paces) == 10 and paces == pytest.approx([248.3] * 10)


def test_a_recording_that_does_not_match_is_not_used():
    assert compare.recorded(None, 10, 2400) is None
    assert compare.recorded(pd.DataFrame(columns=["distance_m", "time_s"]), 10, 2400) is None
    assert compare.recorded(_stream(12, 2500), 10, 2483) is None           # a warm-up in it
    assert compare.recorded(_stream(10, 2900), 10, 2483) is None           # stopped late


def test_a_stop_counts_in_the_part_where_it_was():
    stream = pd.DataFrame({"distance_m": [0, 5000, 5000, 10000], "time_s": [0, 1200, 1260, 2460]})
    paces = compare.part_paces(compare.recorded(stream, 10, 2460), planner.parts(10.0, "Halves"))
    assert paces.sum() * 5 == pytest.approx(2460) and max(paces) == pytest.approx(252)


def test_paces_only_for_races_about_as_long():
    run = compare.recorded(_stream(21.1, 5700), 21.1, 5700)
    assert compare.part_paces(run, planner.parts(10.0, "Every km")) is None
    near = compare.part_paces(run, planner.parts(21.5, "Halves"))
    assert near == pytest.approx([5700 / 21.1] * 2)                        # its own pace, not stretched


def test_a_distance_never_raced_starts_from_the_nearest():
    races = _races({"name": "Port 10K", "date": "2026-04-01", "distance_km": 10, "official_time_s": 2500},
                   {"name": "City Half", "date": "2026-05-01", "distance_km": 21.1, "official_time_s": 5700})
    found = compare.earlier(races, {"id": 99, "name": "Ultra", "type": "road"}, 60.0)
    assert compare.first_choice(found, 60.0, TODAY) == [2, 1]
