"""The progress view's data and figures: built from a small log, never empty-handed."""

from dataclasses import replace

import pandas as pd
import pytest

from myrun.races import store
from myrun.ui import race_charts, race_progress


@pytest.fixture
def log(cfg, tmp_path):
    return replace(cfg, races_dir=tmp_path / "races")


def _add(cfg, name, day, time, km=10, kind="road", **values):
    return store.add(cfg, {"name": name, "date": day, "status": "done", "type": kind,
                           "distance_km": km, "official_time_s": time, **values})


@pytest.fixture
def data(log):
    ids = [_add(log, "Cursa de la Poma 2024", "2024-03-03", "45:00", rank_all=50, total_all=100,
                splits="5k 22:00"),
           _add(log, "Cursa de la Poma 2025", "2025-03-02", "44:00", rank_all=30, total_all=100,
                gun_time_s="44:30", splits="7k 30:00"),
           _add(log, "Cursa del Riu", "2025-06-01", "43:00", rank_all=20, total_all=100),
           _add(log, "Trail del Bosc", "2025-09-01", "1:40:00", km=15, kind="trail", elevation_m=700)]
    built = race_progress.build(store.table(log), pd.DataFrame())
    return built, ids


def test_build_fills_every_part(data):
    built, ids = data
    assert built.history["id"].tolist() == ids[:3]
    assert built.editions["id"].tolist() == ids[:2]
    assert built.pacing["id"].tolist() == [ids[0]]          # the 7 km mat gives no halves
    assert built.efforts["id"].tolist() == [ids[3]]
    assert built.start_loss["loss_s"].tolist() == [30]
    assert built.conditions.empty and built.by_vo2max.empty
    assert built.expected["id"].tolist() == ids[1:3]        # from the race of the year before


def test_race_items_place_a_race(data):
    built, ids = data
    items = dict(race_progress.race_items(built, ids[1]))
    assert items["At 10 km"] == "2nd fastest of 3, +1:00 on the best, a best by 1:00 on the day"
    assert items["This race"] == "2 editions, −1:00 on the one before, the fastest"
    assert items["Start line"] == "30 s after the gun"
    assert items["Expected"].startswith("45:00")
    assert "Halves" not in items
    assert dict(race_progress.race_items(built, ids[0]))["Halves"] == "22:00 and 23:00 (+1:00)"
    assert dict(race_progress.race_items(built, ids[3])).keys() == {"Effort pace"}
    assert race_progress.race_items(built, 999) == []


def test_best_cards(data):
    built, _ = data
    cards = race_progress.best_cards(built.bests)
    assert [card[:3] for card in cards] == [("Best 10 km", "43:00", "Cursa del Riu, 2025")]


def test_empty_log_builds(log):
    built = race_progress.build(store.table(log), pd.DataFrame())
    assert built.history.empty and built.pacing.empty and built.expected.empty
    assert race_progress.race_items(built, 1) == []


def test_figures_build(data):
    built, ids = data
    assert len(race_charts.distance_history(built.history).data) == 3
    assert len(race_charts.edition_paces(built.editions).data) == 1
    assert race_charts.field_position(built.each_rank, built.yearly_rank, "top_all_pct").data
    assert race_charts.effort_pace(built.efforts).data
    assert race_charts.split_difference(built.pacing).data
    frame = race_progress.expected_frame(built)
    assert set(frame["name"]) == {"Cursa de la Poma 2025", "Cursa del Riu"}
    assert race_charts.against_expected(frame, "date").data
    assert race_charts.against_expected(frame, "temp_c").data is not None
    segments = [{"from_km": 0, "to_km": 5, "seconds": 1320, "pace_s_per_km": 264},
                {"from_km": 5, "to_km": 10, "seconds": 1380, "pace_s_per_km": 276}]
    assert race_charts.segment_paces(segments).data[0].text == ("4:24", "4:36")
