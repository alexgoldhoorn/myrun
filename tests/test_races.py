"""The race log: storage, watch matching, text tools, command line and the Races page."""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from myrun import optional
from myrun.activities import activities
from myrun.config import ConfigError, load_config
from myrun.races import match, store, tools
from myrun.races.__main__ import main
from tests.fixture import RACE, TODAY, build_fixture, start_of, write_garmin_csv, write_plan

ROOT = Path(__file__).resolve().parents[1]
RACE_DAY = TODAY - timedelta(days=15)          # the fixture's RACE activity: a 10 km run


@pytest.fixture
def log(cfg, tmp_path):
    return replace(cfg, races_dir=tmp_path / "races")


@pytest.fixture
def today(monkeypatch):
    """The library's "today" is the fixture's TODAY."""
    stamp = pd.Timestamp(TODAY)
    for module in (match, tools):
        monkeypatch.setattr(module, "today_ts", lambda *a, **k: stamp)
    return stamp


def _race(cfg, **values):
    return store.add(cfg, {"name": "Test 10K", "date": RACE_DAY, "status": "done", "type": "road",
                           "distance_km": 10, **values})


# ---- values ------------------------------------------------------------------------------

@pytest.mark.parametrize("text, seconds", [("42:41", 2561), ("0:42:41", 2561), ("01:53:54", 6834),
                                           ("1h53m54s", 6834), ("2561", 2561), ("", None)])
def test_durations_parse(text, seconds):
    assert store.parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["42:61", "abc", "1:2:3:4", "01:41:43[?]"])
def test_a_bad_duration_is_an_error(text):
    with pytest.raises(store.RaceLogError):
        store.parse_duration(text)


def test_values_are_cleaned_by_kind():
    assert store.clean_value("date", "20/09/2026", "%d/%m/%Y") == "2026-09-20"
    assert store.clean_value("date", "20/9/2026") == "2026-09-20"
    assert store.clean_value("type", " Trail ") == "trail"
    assert store.clean_value("start_time", "8:30") == "08:30"
    assert store.clean_value("rank_all", "840") == 840
    assert store.clean_value("distance_km", "21,1") == 21.1
    assert store.clean_value("note", "  ") is None
    for field, bad in (("type", "track"), ("status", "won"), ("web", "example.org"),
                       ("start_time", "25:00"), ("rank_all", "-1"), ("nope", "x")):
        with pytest.raises(store.RaceLogError):
            store.clean_value(field, bad)


# ---- storage -----------------------------------------------------------------------------

def test_the_log_is_off_without_a_directory(cfg):
    assert not store.enabled(cfg)
    with pytest.raises(store.RaceLogError, match="races.dir"):
        store.table(cfg)


def test_add_read_and_percentages(log):
    race_id = _race(log, official_time_s="0:44:42", rank_all=94, total_all=628)
    races = store.table(log)
    assert races.loc[0, "id"] == race_id
    assert races.loc[0, "date"] == pd.Timestamp(RACE_DAY)
    assert races.loc[0, "official_time_s"] == 2682
    assert races.loc[0, "rank_pct"] == 14.97
    assert pd.isna(races.loc[0, "rank_gender_pct"])
    assert store.get(log, race_id)["sources"]["official_time_s"] == "manual"


def test_a_race_needs_a_name_and_a_date(log):
    with pytest.raises(store.RaceLogError):
        store.add(log, {"name": "", "date": "2026-01-01"})
    with pytest.raises(store.RaceLogError):
        store.add(log, {"name": "X", "date": "soon"})


def test_status_defaults_from_the_date(log):
    ahead = store.add(log, {"name": "Next", "date": date.today() + timedelta(days=30)})
    past = store.add(log, {"name": "Last", "date": date.today() - timedelta(days=30)})
    assert store.get(log, ahead)["status"] == "planned"
    assert store.get(log, past)["status"] == "done"


def test_an_automatic_fill_never_replaces_a_value(log):
    race_id = _race(log, official_time_s="44:42")
    changed = store.update(log, race_id, {"official_time_s": "40:00", "rank_all": 12},
                           source="mail", only_empty=True)
    assert changed == {"rank_all": 12}
    race = store.get(log, race_id)
    assert race["official_time_s"] == 2682
    assert race["sources"] == {"type": "manual", "distance_km": "manual",
                               "official_time_s": "manual", "rank_all": "mail"}
    assert store.update(log, race_id, {"official_time_s": "40:00"}) == {"official_time_s": 2400.0}
    assert store.update(log, race_id, {"rank_all": ""}) == {"rank_all": None}
    assert "rank_all" not in store.get(log, race_id)["sources"]
    assert store.update(log, race_id, {"official_time_s": 2400}) == {}


def test_find_by_id_date_name_and_year(log):
    first = store.add(log, {"name": "Cursa de la Mercè", "date": "2025-09-21"})
    second = store.add(log, {"name": "Cursa de la Mercè", "date": "2026-09-20"})
    assert store.find(log, str(first))["id"] == first
    assert store.find(log, "2026-09-20")["id"] == second
    assert store.find(log, "merce 2025")["id"] == first
    with pytest.raises(store.RaceLogError, match="2 races match"):
        store.find(log, "merce")
    with pytest.raises(store.RaceLogError, match="no race"):
        store.find(log, "boston")


def test_delete(log):
    race_id = _race(log)
    assert store.delete(log, race_id)["name"] == "Test 10K"
    assert store.table(log).empty


def test_a_new_field_is_added_to_an_older_database(log):
    _race(log)
    import sqlite3
    conn = sqlite3.connect(store.db_path(log))
    conn.execute("ALTER TABLE races DROP COLUMN note")
    conn.commit()
    conn.close()
    assert "note" in store.table(log).columns


def test_diplomas(log, tmp_path):
    race_id = _race(log)
    pdf = tmp_path / "Diploma: Test/10K.pdf".replace("/", "-")
    pdf.write_bytes(b"%PDF-1.4 test")
    name = store.attach_diploma(log, race_id, path=pdf)
    assert store.diploma_path(log, store.get(log, race_id)).read_bytes() == b"%PDF-1.4 test"
    assert ":" not in name
    assert store.attach_diploma(log, race_id, data=b"%PDF-x", filename="other.pdf",
                                replace=False) == name
    for data, filename in ((b"<html>", "fake.pdf"), (b"x", "run.exe"), (b"", "empty.png")):
        with pytest.raises(store.RaceLogError):
            store.attach_diploma(log, race_id, data=data, filename=filename)
    assert store.attach_diploma(log, race_id, data=b"png", filename="../../up.png") == "up.png"
    assert (store.diplomas_dir(log) / "up.png").is_file()


def test_import_is_repeatable_and_reports_bad_rows(log, tmp_path):
    source = tmp_path / "sheet.csv"
    source.write_text("Race,When,Kind,km,Time,Pos,Of\n"
                      "City 10K,20/09/2026,road,10,00:42:41,840,11390\n"
                      "Hill Trail,12/09/2026,trail,16,01:53:54,54,166\n"
                      "Broken,12/09/2026,trail,16,1:99:00,,\n"
                      ",,,,,,\n")
    columns = {"name": "Race", "date": "When", "type": "Kind", "distance_km": "km",
               "official_time_s": "Time", "rank_all": "Pos", "total_all": "Of"}
    result = store.import_csv(log, source, columns, "%d/%m/%Y")
    assert (result["added"], result["skipped"], len(result["failed"])) == (2, 0, 2)
    again = store.import_csv(log, source, columns, "%d/%m/%Y")
    assert (again["added"], again["skipped"]) == (0, 2)
    assert store.get(log, 1)["sources"]["official_time_s"] == "import"
    with pytest.raises(store.RaceLogError, match="lacks"):
        store.import_csv(log, source, {"name": "Race", "date": "Date"})


def test_export_has_readable_headers_and_values(log):
    _race(log, official_time_s="44:42", rank_all=94, total_all=628, note="windy")
    frame = store.export_frame(log)
    row = frame.iloc[0]
    assert list(frame.columns[:3]) == ["Name", "Date", "Status"]
    assert row["Official time"] == "0:44:42" and row["Rank %"] == "14.97%"
    assert row["Date"] == f"{RACE_DAY:%Y-%m-%d}" and row["Watch time"] == ""


# ---- the watch ---------------------------------------------------------------------------

def test_fill_takes_the_run_of_that_day(log, tmp_path, today):
    log = replace(log, garmin_activities=write_garmin_csv(tmp_path / "g.csv", TODAY))
    race_id = _race(log, status="planned")
    changed = match.fill(log, race_id)
    assert changed["activity_id"] == RACE and changed["watch_distance_km"] == 10.0
    assert changed["watch_time_s"] == 2700 and changed["status"] == "done"
    assert changed["strava_url"].endswith("/activities/4")
    race = store.get(log, race_id)
    assert race["sources"]["watch_time_s"] == "watch"
    assert match.fill(log, race_id) == {}


def test_fill_leaves_a_race_alone_when_no_run_fits(log, today):
    far = _race(log, distance_km=21.1)
    other_day = store.add(log, {"name": "X", "date": RACE_DAY - timedelta(days=1), "distance_km": 10})
    ahead = store.add(log, {"name": "Y", "date": TODAY + timedelta(days=9), "distance_km": 10})
    assert match.fill(log, far) == match.fill(log, other_day) == match.fill(log, ahead) == {}
    assert match.fill_all(log) == []


def test_fill_without_a_distance_takes_the_longest(log, today):
    race_id = store.add(log, {"name": "Z", "date": RACE_DAY})
    assert match.fill(log, race_id)["activity_id"] == RACE


def test_a_run_wins_over_a_walk_of_a_closer_distance():
    day = pd.DataFrame({"activity_id": ["warm-up", "race", "walk home"], "sport": ["Run", "Run", "Walk"],
                        "distance_km": [4.57, 5.045, 5.002]})
    assert match.pick(day, 5)["activity_id"] == "race"
    assert match.pick(day[day["sport"] == "Walk"], 5)["activity_id"] == "walk home"   # a walked march
    assert match.pick(day, None)["activity_id"] == "race"
    assert match.pick(day, 21.1) is None and match.pick(day.iloc[0:0], 5) is None


def test_typed_watch_values_survive_a_fill(log, today):
    race_id = _race(log, watch_time_s="45:10")
    match.fill(log, race_id)
    assert store.get(log, race_id)["watch_time_s"] == 2710


def test_the_plan_adds_planned_races_once(log, tmp_path, today):
    log = replace(log, plan_csv=write_plan(tmp_path / "plan.csv", TODAY))
    added = match.plan_races(log)
    assert len(added) == 1 and added[0]["status"] == "planned"
    assert added[0]["sources"]["distance_km"] == "plan"
    assert match.plan_races(log) == []


def test_sync_reports_what_is_open(log, today):
    _race(log)
    late = store.add(log, {"name": "Missed", "date": TODAY - timedelta(days=2), "status": "planned",
                           "distance_km": 30})
    result = tools.sync(log)
    assert [r["fields"] for r in result["filled"]][0][0] == "activity_id"
    assert [r["id"] for r in result["overdue"]] == [late]
    assert result["pending"][0]["missing"] == list(tools.RESULT_FIELDS)
    assert result["pending"][0]["watch_time_s"] == 2700
    text = tools.sync_text(result)
    assert "Filled from the watch" in text and "no run found" in text and "Result incomplete" in text
    assert tools.sync_text({"planned": [], "filled": [], "overdue": [], "pending": []}).endswith("up to date.")


# ---- the rest of the library reads it -----------------------------------------------------

def test_read_races_comes_from_the_log(log):
    _race(log, official_time_s="44:42", rank_all=94, total_all=628, type="mixed")
    store.add(log, {"name": "Later", "date": date.today() + timedelta(days=20)})
    store.add(log, {"name": "Skipped", "date": RACE_DAY, "status": "dns"})
    races, state = optional.read_races(log)
    assert state.status == "ok" and races["name"].tolist() == ["Test 10K"]
    assert races.loc[0, "official_time_s"] == 2682 and races.loc[0, "rank_pct"] == 14.97
    row = activities(cfg=log).set_index("activity_id").loc[RACE]
    assert row["race_name"] == "Test 10K" and row["surface"] == "mixed"
    assert optional.input_states(log)["race_log"].status == "ok"


def test_config_key(tmp_path, db_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"strava_db": str(db_path), "races": {"dir": str(tmp_path / "r")}}))
    assert load_config(path).races_dir == tmp_path / "r"
    path.write_text(yaml.safe_dump({"strava_db": str(db_path), "races": {"folder": "x"}}))
    with pytest.raises(ConfigError, match="races"):
        load_config(path)


# ---- text and command line -----------------------------------------------------------------

def test_text_tools(log, today):
    log = replace(log, dashboard_url="https://myrun.example.org")
    race_id = _race(log, official_time_s="44:42", rank_all=94, total_all=628)
    store.add(log, {"name": "Spring Half", "date": TODAY + timedelta(days=12), "distance_km": 21.1,
                    "status": "planned"})
    listed = tools.list_text(log)
    assert "1 race(s) run, 1 planned" in listed and "in 12 d" in listed
    assert "44:42 official, 4:28/km rank 94/628 (15.0 %)" in listed
    assert tools.list_text(log, query="nothing") == "No races match."
    shown = tools.show_text(log, "test 10k")
    assert "Official time: 44:42" in shown and "Still missing: diploma" in shown
    assert shown.endswith(f"https://myrun.example.org/Races?race={race_id}")
    assert "10 km: 44:42 (Test 10K" in tools.bests_text(log)


def test_command_line(log, tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"strava_db": str(log.strava_db), "races": {"dir": str(log.races_dir)}}))
    monkeypatch.setenv("MYRUN_CONFIG", str(path))
    assert main(["add", "City 10K", f"{RACE_DAY:%Y-%m-%d}", "distance_km=10", "type=road"]) == 0
    assert "Filled from the watch" in capsys.readouterr().out
    assert main(["set", "city", "official_time_s=44:42", "rank_all=94"]) == 0
    assert main(["set", "city", "official_time_s=40:00", "--if-empty", "--source", "mail"]) == 0
    assert "nothing changed" in capsys.readouterr().out.splitlines()[-1]
    assert main(["set", "city", "official_time_s=nonsense"]) == 1
    assert main(["sync", "--json"]) == 0
    capsys.readouterr()
    assert main(["pending", "--race", "city", "--json"]) == 0
    assert '"missing": ["total_all", "diploma"]' in capsys.readouterr().out
    capsys.readouterr()
    assert main(["export"]) == 0
    assert "City 10K" in capsys.readouterr().out
    assert main(["delete", "city"]) == 0 and main(["show", "city"]) == 1


# ---- the page ------------------------------------------------------------------------------

def _page(tmp_path, monkeypatch, races: bool):
    db = build_fixture(tmp_path / "strava.db", date.today())
    config = {"strava_db": str(db), "cache_dir": str(tmp_path / "cache")}
    if races:
        config["races"] = {"dir": str(tmp_path / "races")}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("MYRUN_CONFIG", str(path))
    return load_config(path)


def _run() -> AppTest:
    at = AppTest.from_file(str(ROOT / "app" / "views" / "races.py"), default_timeout=60)
    at.run()
    return at


def test_page_without_and_with_an_empty_log(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _page(tmp_path / "a", monkeypatch, races=False)
    at = _run()
    assert not at.exception and any("races.dir" in str(c.value) for c in at.caption)
    _page(tmp_path / "b", monkeypatch, races=True)
    at = _run()
    assert not at.exception and any("No races yet" in str(i.value) for i in at.info)


def test_page_shows_and_edits_a_race(tmp_path, monkeypatch):
    cfg = _page(tmp_path, monkeypatch, races=True)
    day = date.today() - timedelta(days=15)
    race_id = store.add(cfg, {"name": "Test 10K", "date": day, "distance_km": 10, "type": "road",
                              "official_time_s": "44:42", "rank_all": 94, "total_all": 628})
    match.fill(cfg, race_id)
    store.update(cfg, race_id, {"category": "M40"}, source="web")
    store.update(cfg, race_id, {"start_time": "10:00"}, source="mail")
    store.add(cfg, {"name": "Spring Half", "date": date.today() + timedelta(days=12)})
    at = _run()
    assert not at.exception
    text = "\n".join(str(m.value) for m in at.markdown)
    assert "Read from the results site, worth a check: category." in text
    assert "Read from mail, worth a check: start." in text
    assert "Official time" in text and "44:42" in text and "94 / 628" in text
    assert "Spring Half" in text and "Best 10 km" in text
    form_input = next(i for i in at.text_input if i.label == "Rank")
    form_input.set_value("90")
    next(b for b in at.button if b.label == "Save").click()
    at.run()
    assert not at.exception
    assert store.get(cfg, race_id)["rank_all"] == 90


def test_gun_time_bib_and_splits_are_fields(log):
    race_id = _race(log, official_time_s="1:35:41", gun_time_s="1:36:41", bib="1700",
                    splits="5k 0:22:47, 10k 0:46:34")
    race = store.get(log, race_id)
    assert (race["gun_time_s"], race["bib"], race["splits"]) == (5801, "1700", "5k 0:22:47, 10k 0:46:34")
    frame = store.export_frame(log)
    assert {"Gun time", "Bib", "Splits"} <= set(frame.columns)
    assert frame.loc[0, "Gun time"] == "1:36:41"
