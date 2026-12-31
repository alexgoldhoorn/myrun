"""The Race plan page in a browserless run: suggest, change, save, send."""

import json
from datetime import date, timedelta

import pytest
import yaml

from myrun.config import load_config
from myrun.races import store
from tests.fixture import build_fixture
from tests.test_app import _text, run_page


@pytest.fixture
def log(tmp_path, monkeypatch):
    today = date.today()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "strava_db": str(build_fixture(tmp_path / "strava.db", today)),
        "cache_dir": str(tmp_path / "cache"), "races": {"dir": str(tmp_path / "races"), "pacepro": True}}))
    monkeypatch.setenv("MYRUN_CONFIG", str(path))
    cfg = load_config()
    store.add(cfg, {"name": "Old 10K", "date": today - timedelta(days=60), "status": "done",
                    "type": "road", "distance_km": 10, "official_time_s": "41:00"})
    return cfg


@pytest.fixture
def ahead(log):
    return store.add(log, {"name": "City 10K", "date": date.today() + timedelta(days=30),
                           "type": "road", "distance_km": 10})


def _time(at, goal):
    return next(t for t in at.text_input if t.label.startswith(f"{goal},"))


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def test_without_races_ahead(log):
    at = run_page("views/plan.py")
    assert not at.exception and "No race ahead" in _text(at)


def test_a_race_without_a_distance_asks_for_it(log):
    store.add(log, {"name": "Mystery", "date": date.today() + timedelta(days=9)})
    at = run_page("views/plan.py")
    assert not at.exception and "Give the distance" in _text(at)
    at.number_input[0].set_value(10.0).run()
    assert not at.exception and "Paces per part" in _text(at)


def test_suggested_goals_saved_and_shown_on_the_races_page(log, ahead):
    at = run_page("views/plan.py")
    assert not at.exception, at.exception
    assert _time(at, "A").value and "Not saved yet." in _text(at)
    _time(at, "A").set_value("40:00").run()
    assert "4:00/km on average, halves 20:00 and 20:00" in _text(at)
    _button(at, "Save plan").click().run()
    assert not at.exception and "Plan saved." in "".join(s.value for s in at.success)
    assert "Not saved yet." not in _text(at) and "Changed since" not in _text(at)
    saved = store.plan(log, ahead)
    assert saved["goals"]["A"]["time_s"] == 2400 and saved["parts"] == "Every km"
    from streamlit.testing.v1 import AppTest

    from tests.test_app import ROOT
    races = AppTest.from_file(str(ROOT / "app" / "views/races.py"), default_timeout=60)
    races.query_params["race"] = str(ahead)
    races.run()
    assert not races.exception and "Goal A" in _text(races) and "40:00, 4:00/km" in _text(races)


def test_a_set_pace_from_a_saved_plan(log, ahead):
    store.save_plan(log, ahead, {"distance_km": 10, "parts": "Halves", "hold_total": False,
                                 "goals": {"A": {"time_s": 2400, "paces": {"0.00-5.00": 250}}}})
    at = run_page("views/plan.py")
    assert not at.exception, at.exception
    text = _text(at)
    assert "Set by you: A 0-5 km at 4:10." in text and "Your paces make it 40:50" in text
    _button(at, "Work out all paces again").click().run()
    assert not at.exception and "Set by you" not in _text(at)


def test_bad_input_is_said_not_raised(log, ahead):
    at = run_page("views/plan.py")
    _time(at, "A").set_value("quick").run()
    assert not at.exception and any("mm:ss" in e.value for e in at.error)
    _time(at, "A").set_value("50:00").run()
    assert any("not in order" in w.value for w in at.warning)


def test_pacepro_request(log, ahead):
    at = run_page("views/plan.py")
    _time(at, "A").set_value("40:00").run()
    _button(at, "Make PacePro plan").click().run()
    assert not at.exception, at.exception
    body = json.loads((log.races_dir / "pacepro" / f"{ahead}-A.request.json").read_text())["payload"]
    assert body["paceBandSummary"]["name"] == "A 40:00 City 10K"
    assert store.plan(log, ahead)["goals"]["A"]["time_s"] == 2400
    assert any("Making the plan" in i.value for i in at.info)


def test_against_an_earlier_edition(log, ahead, monkeypatch):
    import numpy as np
    import pandas as pd

    from myrun import streams
    edition = store.add(log, {"name": "Cursa City", "date": date.today() - timedelta(days=330),
                              "status": "done", "type": "road", "distance_km": 10, "official_time_s": "42:00",
                              "activity_id": "activity-1"})
    monkeypatch.setattr(streams, "activity_streams", lambda activity_id, cfg=None: pd.DataFrame(
        {"distance_m": np.linspace(0, 10050, 100), "time_s": np.linspace(0, 2525, 100)}))
    at = run_page("views/plan.py")
    _time(at, "A").set_value("41:00").run()
    assert not at.exception, at.exception
    assert at.multiselect[0].value[0] == edition
    table = next(d.value for d in at.dataframe if "Scaled" in d.value)
    assert table["A"].tolist() == ["−1:00", "same"]
    paces = next(d.value for d in at.dataframe if any("Cursa City" in str(c) for c in d.value))
    assert paces.iloc[0, 2] == "4:12" and "Goal A" in paces
    at.multiselect[0].set_value([]).run()
    assert not at.exception


def test_paces_that_cannot_work_can_be_dropped(log, ahead):
    slow = {"0.00-5.00": 470}
    store.save_plan(log, ahead, {"distance_km": 10, "parts": "Halves",
                                 "goals": {g: {"time_s": 2400, "paces": slow} for g in "ABC"}})
    at = run_page("views/plan.py")
    assert not at.exception and any("too little time" in e.value for e in at.error)
    assert "Set by you: A 0-5 km at 7:50" in _text(at) and "Give at least one goal" not in _text(at)
    _button(at, "Work out all paces again").click().run()
    assert not at.exception and not at.error and "on average" in _text(at)


def test_a_race_added_on_race_day_is_planned(log):
    at = run_page("views/plan.py")
    next(t for t in at.text_input if t.label == "Name").set_value("Today 10K")
    next(t for t in at.text_input if t.label == "Distance (km)").set_value("10")
    at.date_input[0].set_value(date.today())
    next(t for t in at.text_input if t.label.startswith("Start")).set_value("9 o'clock")
    _button(at, "Add").click().run()
    assert at.error and next(t for t in at.text_input if t.label == "Name").value == "Today 10K"
    next(t for t in at.text_input if t.label.startswith("Start")).set_value("09:00")
    _button(at, "Add").click().run()
    assert not at.exception, at.exception
    races = store.table(log)
    assert races.loc[races["name"] == "Today 10K", "status"].tolist() == ["planned"]
    assert next(t for t in at.text_input if t.label == "Name").value == ""


def test_save_keeps_the_garmin_course_typed_below(log, ahead):
    at = run_page("views/plan.py")
    next(t for t in at.text_input if t.label.startswith("Garmin course")).set_value(
        "https://connect.garmin.com/app/course/123").run()
    _button(at, "Save plan").click().run()
    assert not at.exception and store.plan(log, ahead)["garmin_course"] == 123
    assert "Changed since" not in _text(at)


def test_the_button_for_the_suggestion_shows_only_when_it_changes_something(log, ahead):
    at = run_page("views/plan.py")
    assert not [b for b in at.button if b.label == "Use these times"]
    before = _time(at, "A").value
    _time(at, "A").set_value("50:00").run()
    _button(at, "Use these times").click().run()
    assert not at.exception and _time(at, "A").value == before


def test_goal_times_and_race_reach_the_browser_on_every_run(log, ahead):
    """A value set through the session state is sent once: when a rerun cuts off the first
    run, the browser never gets it and shows an empty box over a plan that has a time."""
    store.add(log, {"name": "Sooner 10K", "date": date.today() + timedelta(days=9), "distance_km": 10})
    from streamlit.testing.v1 import AppTest

    from tests.test_app import ROOT
    at = AppTest.from_file(str(ROOT / "app" / "views/plan.py"), default_timeout=60)
    at.query_params["race"] = str(ahead)
    at.run().run()
    assert not at.exception
    for goal in "ABC":
        assert _time(at, goal).proto.default == _time(at, goal).value != ""
    race = next(s for s in at.selectbox if s.label == "Race")
    assert race.value == ahead and "City 10K" in race.options[race.proto.default]


def test_saved_times_come_back_after_another_distance(log, ahead):
    at = run_page("views/plan.py")
    _time(at, "A").set_value("40:00").run()
    _button(at, "Save plan").click().run()
    km = at.number_input[0]
    km.set_value(12.0).run()
    assert not at.exception and _time(at, "A").value != "40:00"
    at.number_input[0].set_value(10.0).run()
    assert _time(at, "A").value == "40:00"
