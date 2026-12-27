"""Race progress: bests, editions, ranks, pacing, climb, the text reports and the command."""

from dataclasses import replace

import pandas as pd
import pytest
import yaml

from myrun.races import progress, store
from myrun.races.__main__ import main

TODAY = "2026-06-15"


@pytest.fixture
def log(cfg, tmp_path):
    return replace(cfg, races_dir=tmp_path / "races")


def _add(cfg, name, day, time=None, km=10, kind="road", **values):
    return store.add(cfg, {"name": name, "date": day, "status": "done", "type": kind,
                           "distance_km": km, "official_time_s": time, **values})


def _history(cfg):
    return [_add(cfg, "12a Cursa de la Poma 2024", "2024-03-03", "45:00", rank_all=50, total_all=100),
            _add(cfg, "XIII Cursa de la Poma", "2025-03-02", "44:00", rank_all=30, total_all=100),
            _add(cfg, "14ª Cursa de la Poma 2026", "2026-03-01", "43:25", gun_time_s="44:00",
                 rank_all=20, total_all=100)]


@pytest.mark.parametrize("km, kind, label", [(10.2, "road", "10 km"), (21.097, "road", "Half marathon"),
                                             (10, "trail", None), (15, "road", None),
                                             (float("nan"), "road", None), (None, "road", None)])
def test_distance_key(km, kind, label):
    assert progress.distance_key(km, kind) == label


def test_everything_takes_an_empty_log(log):
    for races in (pd.DataFrame(), store.table(log), None):
        for function in (progress.per_distance, progress.editions, progress.bests,
                         progress.seasons, progress.efforts, progress.start_loss):
            assert function(races).empty
        assert all(frame.empty for frame in progress.percentiles(races))
        assert progress.series_of(races, 1).empty
    assert progress.report_text(log) == "No races run yet."


def test_missing_values_do_not_fail(log):
    race_id = store.add(log, {"name": "Bare", "date": "2025-01-05", "status": "done"})
    store.add(log, {"name": "Bare", "date": "2026-01-04", "status": "done"})
    races = store.table(log)
    assert progress.per_distance(races).empty and progress.editions(races).empty
    assert progress.pacing(store.get(log, race_id)) is None
    assert progress.effort(store.get(log, race_id)) is None
    assert progress.seasons(races)["km"].tolist() == [0, 0]
    assert "2025: 1 race(s)" in progress.report_text(log)
    assert "none in the log" in progress.race_text(log, str(race_id))
    assert progress.headline(log, str(race_id)) == ""


def test_per_distance_and_ties(log):
    _add(log, "A", "2024-01-01", "45:00")
    _add(log, "B", "2025-01-01", "44:00")
    _add(log, "C", "2025-06-01", "44:00")
    _add(log, "D", "2026-01-01", "46:12")
    _add(log, "Planned", "2026-02-01", "30:00", km=10, note="x")
    store.update(log, 5, {"status": "planned"})
    frame = progress.per_distance(store.table(log))
    assert frame.columns.tolist() == progress.PER_DISTANCE_COLUMNS
    assert frame["is_best"].tolist() == [True, True, False, False]
    assert frame["gap_to_best_s"].tolist() == [60, 0, 0, 132]
    assert frame["gap_to_then_s"].tolist()[1:] == [-60, 0, 132]
    assert pd.isna(frame.loc[0, "best_before_s"]) and frame.loc[1, "pace_s_per_km"] == 264
    assert frame.loc[3, "gap_to_best_pct"] == pytest.approx(5.0)


def test_bests_and_seasons(log):
    _history(log)
    _add(log, "Hill", "2026-04-01", "2:00:00", km=18, kind="trail", elevation_m=900)
    races = store.table(log)
    best = progress.bests(races, today=TODAY).iloc[0]
    assert (best["distance"], best["time_s"], best["races"]) == ("10 km", 2605, 3)
    assert (best["current_year_s"], best["previous_year_s"]) == (2605, 2640)
    seasons = progress.seasons(races)
    assert seasons["year"].tolist() == [2024, 2025, 2026]
    assert seasons["bests"].tolist() == [1, 1, 1]
    last = seasons.iloc[-1]
    assert (last["races"], last["km"], last["road"], last["trail"]) == (2, 28, 1, 1)
    assert last["median_rank_pct"] == 20


def test_editions_group_by_name_and_distance(log):
    ids = _history(log)
    _add(log, "Cursa de la Poma 5K", "2024-03-03", "21:00", km=5)
    _add(log, "Cursa de la Poma", "2025-03-02", "20:30", km=5.2)
    _add(log, "15è Cross dels Ànecs", "2025-05-01", "50:00")
    _add(log, "Cross dels Anecs, 2026", "2026-05-01", None)
    _add(log, "Once only", "2026-05-02", "40:00")
    races = store.table(log)
    frame = progress.editions(races)
    assert sorted(frame["series"].unique()) == ["cross anecs", "cursa poma (10 km)",
                                                "cursa poma (5.1 km)"]
    ten = progress.series_of(races, ids[1])
    assert ten["id"].tolist() == ids and set(ten["name"]) == {"14ª Cursa de la Poma 2026"}
    assert ten["change_s"].tolist()[1:] == [-60, -35]
    assert ten["change_pct"].iloc[1] == pytest.approx(-60 / 2700 * 100)
    assert ten["is_best_edition"].tolist() == [False, False, True]
    ducks = frame[frame["series"] == "cross anecs"]
    assert pd.isna(ducks["change_s"].iloc[1])
    assert progress.series_of(races, 999).empty


def test_editions_ignore_filler_words_and_stages_and_compare_pace_on_a_new_course(log):
    first = _add(log, "Sant Silvestre del Pla", "2024-12-26", "50:00", km=10)
    longer = _add(log, "Sant Silvestre Pla", "2025-12-26", "54:00", km=11)
    _add(log, "Day 1 - Illa trail", "2025-06-01", "60:00", km=10)
    _add(log, "Day 3 - Illa trail", "2025-06-03", "58:00", km=10)
    frame = progress.editions(store.table(log))
    assert frame["id"].tolist() == [first, longer]          # the stage race is no series
    assert pd.isna(frame["change_s"].iloc[1])               # 10 km against 11 km: pace only
    assert frame["change_pct"].iloc[1] == pytest.approx((54 / 11 - 5) / 5 * 100)
    assert frame["is_best_edition"].tolist() == [False, True]


def test_percentiles_and_yearly_medians(log):
    _history(log)
    _add(log, "No rank", "2026-04-01", "40:00")
    each, yearly = progress.percentiles(store.table(log))
    assert each["top_all_pct"].tolist() == [50, 30, 20]
    assert each["top_gender_pct"].isna().all()
    assert yearly[["year", "top_all_pct", "races"]].values.tolist() == [
        [2024, 50, 1], [2025, 30, 1], [2026, 20, 1]]


@pytest.mark.parametrize("text", ["5k 0:22:00, 10k 0:45:00", "k5 22:00;k10 45:00",
                                  "5000m 22:00,10000m 45:00", "5 km: 22:00, 10 km: 45:00"])
def test_split_labels(text):
    segments = progress.parse_splits(text, 15, 4200)
    assert [(s["from_km"], s["to_km"], s["seconds"]) for s in segments] == [
        (0, 5, 1320), (5, 10, 1380), (10, 15, 1500)]
    assert segments[0]["pace_s_per_km"] == 264


def test_splits_that_do_not_parse_are_dropped():
    assert progress.parse_splits("") == progress.parse_splits(None) == []
    assert progress.parse_splits("nonsense, 5k 9:99, 3k") == []
    text = "5k 22:00, 7k 21:00, abc, 8k 36:00"
    assert [s["to_km"] for s in progress.parse_splits(text)] == [5, 8]
    half = progress.parse_splits("mitja 1:40:00", 42.2, 12600)
    assert half[0]["to_km"] == pytest.approx(21.0975)
    finish = progress.parse_splits("10k 45:00, 21097m 1:35:00", 21.1, 5700)
    assert [s["to_km"] for s in finish] == [10, 21.1]


def test_pacing():
    race = {"distance_km": 10, "official_time_s": 2700, "splits": "4.6k 18:24, 8k 36:00"}
    result = progress.pacing(race)                   # 4:00, then 5:11 and 4:30 per km
    assert result["first_half_s"] == pytest.approx(1104 + 0.4 * 1056 / 3.4)
    assert result["second_half_s"] == pytest.approx(2700 - result["first_half_s"])
    assert result["split_diff_s"] > 0 and result["verdict"] == "positive"
    assert result["fade_pct"] == pytest.approx((1056 / 3.4 / 240 - 1) * 100)
    assert progress.pacing({**race, "splits": "5k 23:00"})["verdict"] == "negative"
    assert progress.pacing({**race, "splits": "5k 22:30"})["verdict"] == "even"
    assert progress.pacing({**race, "splits": None}) is None
    off_centre = progress.pacing({**race, "splits": "7k 30:00"})
    assert off_centre["verdict"] is None and off_centre["first_half_s"] is None
    assert len(off_centre["segments"]) == 2
    assert progress.pacing({**race, "official_time_s": float("nan")}) is None


def test_effort_and_start_loss(log):
    hill = _add(log, "Hill", "2026-04-01", "2:00:00", km=18, kind="trail", elevation_m=600)
    _add(log, "Flat trail", "2026-04-08", None, km=10, kind="trail")
    _add(log, "Flat road", "2026-04-09", "45:00", elevation_m=50, gun_time_s="44:00")
    _add(log, "Late", "2026-04-10", "45:00", gun_time_s="1:30:00")
    _add(log, "Ok", "2026-04-11", "45:00", gun_time_s="45:40")
    races = store.table(log)
    frame = progress.efforts(races)
    assert frame["name"].tolist() == ["Hill", "Flat trail"]
    assert frame.loc[0, "effort_km"] == 24 and frame.loc[0, "effort_pace_s_per_km"] == 300
    assert pd.isna(frame.loc[1, "effort_pace_s_per_km"])
    assert progress.effort(store.get(log, hill))["effort_pace_s_per_km"] == 300
    assert progress.start_loss(races)[["name", "loss_s"]].values.tolist() == [["Ok", 40]]


def test_headline(log):
    ids = _history(log)
    assert progress.headline(log, str(ids[0])) == ""
    assert progress.headline(log, str(ids[2])) == (
        "New best at 10 km: 43:25, 35 s faster than XIII Cursa de la Poma 2025")
    for day, time in (("2024-05-01", "1:10:00"), ("2025-05-01", "1:08:00")):
        last = _add(log, "Ronda Inventada", day, time, km=15)
    assert progress.headline(log, str(last)) == "Fastest of 2 editions, 2:00 faster than 2024"
    tie = _add(log, "Ronda Inventada", "2026-05-01", "1:08:00", km=15)
    assert progress.headline(log, str(tie)) == progress.headline(log, str(last)) == ""


def test_report_and_race_text(log):
    ids = _history(log)
    store.update(log, ids[2], {"splits": "5k 0:22:00", "elevation_m": 80})
    for number in range(9):
        _add(log, f"Short {'abcdefghi'[number]}", f"2023-01-{number + 1:02d}", "25:00", km=5)
    text = progress.report_text(log, today=TODAY)
    for part in ("Bests", "Repeated races:", "(3 editions)", "Seasons:", "Start line: 35 s"):
        assert part in text
    assert "Short b" in text and "  Short a\n" not in text.split("5 km, oldest first:")[1]
    only = progress.report_text(log, "5K", today=TODAY)
    assert only.count("2023-01-") == 10 and "Seasons" not in only
    assert "No road race at marathon" in progress.report_text(log, "marathon")
    with pytest.raises(store.RaceLogError, match="distance"):
        progress.report_text(log, "15k")
    shown = progress.race_text(log, str(ids[2]))
    for part in ("overall top 20.0 %", "number 1 of 3", "35 s faster (new best)",
                 "Earlier editions:", "this one 1:35 faster", "Pacing: negative",
                 "Climb: 8 m per km", "Start line: 35 s"):
        assert part in shown
    ahead = store.add(log, {"name": "Ahead", "date": "2099-01-01"})
    assert "Not run" in progress.race_text(log, str(ahead))


def test_command_line(log, tmp_path, monkeypatch, capsys):
    ids = _history(log)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"strava_db": str(log.strava_db), "races": {"dir": str(log.races_dir)}}))
    monkeypatch.setenv("MYRUN_CONFIG", str(path))
    assert main(["progress"]) == 0 and "Repeated races:" in capsys.readouterr().out
    assert main(["progress", "--distance", "10k"]) == 0
    assert "10 km, oldest first" in capsys.readouterr().out
    assert main(["progress", "--race", str(ids[2])]) == 0
    assert "Earlier editions" in capsys.readouterr().out
    assert main(["progress", "--race", str(ids[2]), "--headline"]) == 0
    assert capsys.readouterr().out.startswith("New best at 10 km")
    assert main(["progress", "--race", str(ids[0]), "--headline"]) == 0
    assert capsys.readouterr().out == ""
    assert main(["progress", "--headline"]) == 1
    assert main(["progress", "--distance", "3k"]) == 1


def test_series_names_keep_short_words_that_look_like_numerals():
    assert progress._series_name("XII Cursa del Vi 2024") == "cursa vi"
    assert progress._series_name("Cursa XL") == "cursa xl"
    assert progress._series_name("Cursa Popular XXIII") == "cursa popular"


def test_editions_keep_a_series_with_two_races_in_one_year(log):
    ids = [_add(log, "Cursa de Cap d'Any", day, time) for day, time in
           (("2022-01-02", "45:00"), ("2022-12-31", "44:00"), ("2023-12-31", "43:00"))]
    assert progress.editions(store.table(log))["id"].tolist() == ids


def test_editions_on_one_course_compare_by_time_and_count_a_race_without_distance(log):
    first = _add(log, "Cursa del Pont", "2022-05-01", "40:00", km=None)
    _add(log, "Cursa del Pont", "2023-05-01", "40:00", km=9.8)
    last = _add(log, "Cursa del Pont", "2024-05-01", "40:20", km=10)
    frame = progress.editions(store.table(log))
    assert frame["is_best_edition"].tolist() == [True, True, False]     # by time, not by pace
    assert frame["change_s"].tolist()[1:] == [0, 20]
    assert progress.headline(log, str(last)) == ""
    assert progress.headline(log, str(first)) == ""                     # a tie is no headline


def test_race_text_falls_back_to_the_watch_time(log):
    race_id = _add(log, "Trail sense xip", "2025-05-01", None, km=12, kind="trail",
                   watch_time_s="1:10:00")
    assert "1:10:00 on the watch" in progress.race_text(log, str(race_id))
