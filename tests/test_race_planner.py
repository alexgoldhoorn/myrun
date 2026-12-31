"""The race planner: parts, effort, goals, set paces, and what goes to PacePro."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from myrun.races import pacepro, planner, store, tools


@pytest.fixture
def log(cfg, tmp_path):
    return replace(cfg, races_dir=tmp_path / "races", pacepro=True)


def goal(time_s, finish_pct=0.0, paces=None):
    return {"time_s": time_s, "finish_pct": finish_pct, "paces": paces or {}}


def hill(length_m=10_000, top_m=5_000, grade=0.05):
    """Flat to 4 km, up to 5 km, down to 6 km, flat."""
    d = np.arange(0, length_m + 1, 10.0)
    ele = np.interp(d, [0, top_m - 1000, top_m, top_m + 1000, length_m], [0, 0, 1000 * grade, 0, 0])
    return pd.DataFrame({"dist_m": d, "ele": ele, "lat": 41.0, "lon": 2.0})


# ---- parts ---------------------------------------------------------------------------------

def test_parts_cover_the_whole_race():
    five = planner.parts(21.1, "Every 5 km")
    assert five["to_km"].tolist() == [5, 10, 15, 20, 21.1]
    assert five["part"].tolist()[-1] == "20-21.1 km"
    assert len(planner.parts(10, "Every km")) == 10
    assert len(planner.parts(10.14, "Every km")) == 11
    assert planner.parts(21.1, "Halves")["km"].tolist() == pytest.approx([10.55, 10.55])
    for choice in ("Every km", "Every 5 km", "Halves", "My own"):
        assert planner.parts(21.1, choice)["km"].sum() == pytest.approx(21.1)


def test_own_parts_drop_marks_that_make_no_part():
    own = planner.parts(10, "My own", "4 Bridge\n4,0 Again\n8.5 Climb\n10 End\n12 Past it\nnonsense")
    assert own["part"].tolist() == ["Bridge", "Climb", "Finish"]
    assert own["to_km"].tolist() == [4, 8.5, 10]


# ---- times ---------------------------------------------------------------------------------

def test_flat_even_race_has_one_pace():
    course = planner.flat_course(10)
    done = planner.schedule(course, planner.parts(10, "Every km"), goal(2400))
    split = planner.splits(done, planner.km_ends(10))
    assert split["pace_s"].to_numpy() == pytest.approx(240)
    assert done.total_s == pytest.approx(2400)


def test_faster_second_half():
    done = planner.schedule(planner.flat_course(10), planner.parts(10, "Every km"), goal(2400, 2.0))
    first = float(done.at(5))
    assert done.total_s == pytest.approx(2400)
    assert (first - (2400 - first)) / 1200 == pytest.approx(0.02, abs=0.0005)
    paces = planner.splits(done, planner.km_ends(10))["pace_s"]
    assert (np.diff(paces) < 0).all()                       # a steady change, no jump


def test_a_set_pace_is_kept_and_the_rest_takes_the_difference():
    table = planner.parts(10, "Every km")
    done = planner.schedule(planner.flat_course(10), table, goal(2400, paces={"0.00-1.00": 250}))
    paces = planner.splits(done, table["to_km"])["pace_s"].to_numpy()
    assert paces[0] == pytest.approx(250)
    assert paces[1:] == pytest.approx((2400 - 250) / 9)
    assert done.total_s == pytest.approx(2400)
    assert done.pinned == {"0.00-1.00"}


def test_a_set_pace_moves_the_total_when_it_is_not_held():
    table = planner.parts(10, "Every km")
    done = planner.schedule(planner.flat_course(10), table, goal(2400, paces={"0.00-1.00": 250}), hold_total=False)
    assert done.total_s == pytest.approx(2410)
    assert planner.splits(done, table["to_km"])["pace_s"].to_numpy()[1:] == pytest.approx(240)


def test_all_paces_set_make_the_total():
    done = planner.schedule(planner.flat_course(10), planner.parts(10, "Halves"),
                            goal(2400, paces={"0.00-5.00": 250, "5.00-10.00": 230}))
    assert done.total_s == pytest.approx(2400)
    done = planner.schedule(planner.flat_course(10), planner.parts(10, "Halves"),
                            goal(2400, paces={"0.00-5.00": 250, "5.00-10.00": 240}))
    assert done.total_s == pytest.approx(2450)


def test_paces_that_leave_no_time_are_refused():
    with pytest.raises(planner.PlanError, match="too little time"):
        planner.schedule(planner.flat_course(10), planner.parts(10, "Halves"), goal(2400, paces={"0.00-5.00": 460}))
    with pytest.raises(planner.PlanError):
        planner.schedule(planner.flat_course(10), planner.parts(10, "Halves"), goal(None))


def test_a_pace_for_a_part_that_is_gone_is_ignored():
    done = planner.schedule(planner.flat_course(10), planner.parts(10, "Halves"), goal(2400, paces={"0.00-1.00": 250}))
    assert not done.pinned and float(done.at(5)) == pytest.approx(1200)


# ---- hills ---------------------------------------------------------------------------------

def test_a_climb_gets_more_time():
    course = planner.route_course(hill(), 10)
    paces = planner.splits(planner.schedule(course, planner.parts(10, "Every km"), goal(3000)),
                           planner.km_ends(10))["pace_s"].to_numpy()
    assert paces[4] > 1.4 * paces[0]                        # 5 % is 50 m: half a km-effort more
    assert paces.sum() == pytest.approx(3000)
    hills = planner.climbs(course, planner.parts(10, "Every km"))
    assert hills["d_plus_m"].tolist()[4] == pytest.approx(50, abs=1)
    assert hills["d_minus_m"].tolist()[5] == pytest.approx(50, abs=1)


def test_the_learned_curve_also_speeds_up_a_descent():
    curve = pd.Series({-5.0: 0.9, 0.0: 1.0, 5.0: 1.2})
    course = planner.route_course(hill(), 10, curve)
    paces = planner.splits(planner.schedule(course, planner.parts(10, "Every km"), goal(3000)),
                           planner.km_ends(10))["pace_s"].to_numpy()
    assert paces[4] / paces[0] == pytest.approx(1.2, abs=0.02)
    assert paces[5] / paces[0] == pytest.approx(0.9, abs=0.02)


def test_a_route_is_stretched_to_the_official_distance():
    course = planner.route_course(hill(10_170), 10)
    assert course.distance_km == 10 and len(course.points) == len(course.km)


def test_a_route_with_gaps_in_its_heights_still_plans():
    points = hill()
    points.loc[100:120, "ele"] = np.nan
    assert np.isfinite(planner.route_course(points, 10).weight).all()
    points["ele"] = np.nan
    assert planner.route_course(points, 10).weight[-1] == pytest.approx(10)


# ---- typed values --------------------------------------------------------------------------

def test_typed_times_and_paces():
    assert planner.parse_time("41:30") == 2490 and planner.parse_time("1:32:00") == 5520
    assert planner.parse_time(" ") is None
    for bad in ("90", "1:75", "abc"):
        with pytest.raises(planner.PlanError):
            planner.parse_time(bad)
    assert planner.parse_pace("4:21") == planner.parse_pace("4.21/km") == 261
    assert planner.parse_pace("") is None
    for bad in ("4", "4:70", "0:30", "45:00"):
        with pytest.raises(planner.PlanError):
            planner.parse_pace(bad)


# ---- suggestions ---------------------------------------------------------------------------

def _done(log, day, km, time, kind="road", climb=None):
    return store.add(log, {"name": f"R {day}", "date": day, "status": "done", "type": kind,
                           "distance_km": km, "official_time_s": time, "elevation_m": climb})


def test_suggestion_from_the_best_of_the_last_year(log):
    _done(log, "2026-03-01", 10, "42:00")
    _done(log, "2026-09-01", 10, "41:00")
    races = store.table(log)
    today = pd.Timestamp("2026-12-01")
    found = planner.suggest(races, 10, today=today)
    assert found["A"] < found["B"] < found["C"] and found["B"] == pytest.approx(2460 * 1.01, abs=6)
    assert "10 km in 41:00" in found["basis"]
    assert "too fast" in planner.suggest(races, 42.2, today=today)["basis"]
    assert planner.suggest(races, 10, today=pd.Timestamp("2028-01-01")) is None
    assert planner.suggest(races, None) is None


def test_last_years_edition_still_counts_on_race_day(log):
    _done(log, "2025-12-31", 10, "41:23")
    _done(log, "2026-04-12", 10, "42:31")
    for day in ("2026-12-30", "2026-12-31", "2027-01-20"):
        assert "41:23" in planner.suggest(store.table(log), 10, today=pd.Timestamp(day))["basis"]


def test_more_climb_than_the_best_race_costs_time(log):
    _done(log, "2026-09-01", 10, "41:00", climb=50)
    races, today = store.table(log), pd.Timestamp("2026-12-01")
    flat, hills = (planner.suggest(races, 10, climb, "road", today) for climb in (50, 140))
    assert hills["B"] - flat["B"] == pytest.approx(2460 * 0.018, abs=10)
    assert "9 m/km more climb" in hills["basis"] and "climb" not in flat["basis"]


def test_routes_with_the_races_name_come_first():
    names = {"a": "La Mitja de Granollers", "b": "Mitja de Terrassa 2023", "c": "Morning Run"}
    assert planner.by_likeness("Mitja de Terrassa", names)[0] == "b"
    assert planner.by_likeness("City 10K", names) == ["a", "b", "c"]


def test_hilly_races_are_suggested_from_hilly_ones(log):
    _done(log, "2026-03-01", 10, "42:00")
    _done(log, "2026-04-01", 15, "1:50:00", "trail", 700)
    _done(log, "2026-05-01", 16, "1:55:00", "trail", 750)
    races = store.table(log)
    found = planner.suggest(races, 16, 700, "trail", pd.Timestamp("2026-12-01"))
    assert 1.4 * 3600 < found["A"] < found["B"] < found["C"] < 2.3 * 3600
    assert planner.suggest(races, 16, None, "trail") is None


# ---- storage -------------------------------------------------------------------------------

def test_plan_is_kept_and_goes_with_the_race(log):
    race = store.add(log, {"name": "City 10K", "date": "2030-01-01", "distance_km": 10})
    assert store.plan(log, race) is None
    plan = planner.empty(10)
    plan["goals"]["A"].update(time_s=2400.0, total_s=2410.0)
    store.save_plan(log, race, plan)
    store.save_plan(log, race, plan)
    assert store.plan(log, race) == plan
    assert planner.goals_text(plan) == [("A", "40:10, 4:01/km")]
    assert "Goal A: 40:10, 4:01/km" in tools.show_text(log, str(race))
    assert planner.merged({"goals": {"B": {"time_s": 1.0}}, "parts": "gone"}, 21.1)["parts"] == "Every 5 km"
    store.delete(log, race)
    assert store.plan(log, race) is None
    with pytest.raises(store.RaceLogError):
        store.save_plan(log, 999, plan)


# ---- PacePro -------------------------------------------------------------------------------

def _payload(distance=10.14, total=2483.4, per_km=True, **kwargs):
    table = planner.parts(distance, "Every km" if per_km else "Halves")
    done = planner.schedule(planner.flat_course(distance), table, goal(total))
    return pacepro.payload({"name": "City 10K (start 17:15)"}, "A", done, table["to_km"], per_km=per_km, **kwargs)


def test_payload_adds_up():
    body = _payload(garmin_course=7)
    head, rows = body["paceBandSummary"], body["paceBandSplits"]
    assert head["name"] == "A 41:23 City 10K" and head["courseId"] == 7
    assert head["splitType"] == "DISTANCE_KILOMETER" and _payload(per_km=False)["paceBandSummary"]["splitType"] == "ELEVATION"
    assert len(rows) == 11 and head["totalDistance"] == rows[-1]["cumulativeDistanceFromStart"] == 10140
    assert rows[-1]["cumulativeTimeFromStart"] == head["goalTime"] == 2483
    assert sum(r["splitDistance"] for r in rows) == pytest.approx(10140)
    assert sum(r["splitDistance"] / r["splitAvgSpeed"] for r in rows) == pytest.approx(2483, abs=0.05)
    json.dumps(body)


def test_course_links():
    assert pacepro.course_id("https://connect.garmin.com/app/course/424731329") == 424731329
    assert pacepro.course_id("https://connect.garmin.com/modern/course/42?x=1") == 42
    assert pacepro.course_id("42") == 42 and pacepro.course_id("") is None
    for bad in ("https://example.com/course/42", "https://connect.garmin.com/app/activity/42", "x"):
        with pytest.raises(planner.PlanError):
            pacepro.course_id(bad)


def test_request_and_answer(log):
    assert pacepro.status(log, 3, "A")["state"] == "none"
    path = pacepro.request(log, 3, "A", _payload())
    assert pacepro.status(log, 3, "A")["state"] == "waiting"
    assert json.loads(path.read_text())["payload"]["paceBandSplits"]
    path.rename(path.with_name("3-A.sending.json"))
    assert pacepro.status(log, 3, "A")["state"] == "waiting"
    answer = path.with_name("3-A.result.json")
    answer.write_text(json.dumps({"ok": True, "id": 1, "url": "https://x", "at": "2030-01-01T10:00:00"}))
    path.with_name("3-A.sending.json").unlink()
    assert pacepro.status(log, 3, "A")["state"] == "done"
    answer.write_text(json.dumps({"ok": False, "error": "no"}))
    assert pacepro.status(log, 3, "A")["state"] == "failed"
    pacepro.request(log, 3, "A", _payload())
    assert pacepro.status(log, 3, "A")["state"] == "waiting" and not answer.exists()
    with pytest.raises(planner.PlanError):
        pacepro.status(log, 3, "../x")


def test_a_set_pace_stays_with_its_part():
    """km 4-5 at 3:45 says nothing about the pace of 0-5 km."""
    paces = {"4.00-5.00": 225.0}
    done = planner.schedule(planner.flat_course(10), planner.parts(10, "Every km"), goal(2400, paces=paces))
    assert done.pinned == {"4.00-5.00"}
    halves = planner.schedule(planner.flat_course(10), planner.parts(10, "Halves"), goal(2400, paces=paces))
    assert not halves.pinned and float(halves.at(5)) == pytest.approx(1200)


def test_two_parts_of_one_name_are_told_apart():
    table = planner.parts(20, "My own", "5 Aid station\n10 Top\n15 Aid station")
    assert table["part"].tolist() == ["Aid station (5 km)", "Top", "Aid station (15 km)", "Finish"]


def test_the_climb_does_not_depend_on_the_parts():
    course = planner.route_course(hill(), 10.0)
    assert planner.total_climb(course) == pytest.approx(50)
    assert planner.total_climb(planner.flat_course(10.0)) is None
