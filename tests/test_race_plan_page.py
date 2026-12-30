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
                                 "goals": {"A": {"time_s": 2400, "paces": {"5.00": 250}}}})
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
