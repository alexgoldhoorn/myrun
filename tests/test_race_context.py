"""Race context: the weather class, and predicted against actual times. Hand-built frames."""

from dataclasses import replace

import pandas as pd
import pytest

from myrun.races import context


def _races(*rows):
    base = {"status": "done", "type": "road", "distance_km": 10.0, "official_time_s": 2500.0,
            "activity_id": None, "date": "2024-06-01"}
    out = pd.DataFrame([{**base, "id": i, **row} for i, row in enumerate(rows, 1)])
    out["date"] = pd.to_datetime(out["date"])
    return out


def _vo2(**values):
    return pd.Series({pd.Timestamp(d.replace("d", "").replace("_", "-")): v
                      for d, v in values.items()}, dtype="float64")


@pytest.mark.parametrize("temp, dew, heat", [
    (11.9, 9.9, "cool"), (12, 0, "mild"), (5, 10, "mild"), (19, 0, "warm"), (10, 15, "warm"),
    (24, 0, "hot"), (15, 18, "hot"), (None, 16, "warm"), (25, None, "hot"), (None, None, None)])
def test_heat_thresholds(temp, dew, heat):
    assert context.heat_class(temp, dew) == heat


def test_conditions_only_for_linked_activities_with_weather():
    races = _races({"activity_id": "a"}, {"activity_id": "b"}, {"activity_id": None},
                   {"activity_id": "gone"})
    acts = pd.DataFrame([
        {"activity_id": "a", "temp_c": 18.0, "feels_like_c": 19.0, "humidity_pct": 72.0,
         "dew_point_c": 15.0},
        {"activity_id": "b", "temp_c": float("nan"), "feels_like_c": float("nan"),
         "humidity_pct": float("nan"), "dew_point_c": float("nan")}])
    out = context.conditions(races, acts)
    assert list(out.columns) == list(context.CONDITION_COLUMNS)
    assert out["id"].tolist() == [1]
    assert context.conditions_text(out.iloc[0]) == "18 °C, feels 19, humidity 72 %, warm"


def test_conditions_tolerate_missing_columns():
    races = _races({"activity_id": "a"})
    out = context.conditions(races, pd.DataFrame([{"activity_id": "a", "temp_c": 8}]))
    assert context.conditions_text(out.iloc[0]) == "8 °C, cool"
    assert context.conditions(races, pd.DataFrame([{"activity_id": "a"}])).empty


@pytest.mark.parametrize("km, seconds", [(5, 19 * 60 + 57), (10, 41 * 60 + 21),
                                         (21.0975, 3600 + 31 * 60 + 35),
                                         (42.195, 3 * 3600 + 10 * 60 + 49)])
def test_daniels_gilbert_reference_times(km, seconds):
    # the published tables round: the equations give the marathon about 9 s faster
    assert context.vdot_time_s(50, km) == pytest.approx(seconds, abs=10)


@pytest.mark.parametrize("vo2, km", [(None, 10), (50, None), (0, 10), (50, 0), (50, 10000)])
def test_no_time_without_usable_input(vo2, km):
    assert context.vdot_time_s(vo2, km) is None


def test_vo2max_closest_before_the_race():
    vo2 = _vo2(d2024_05_01=45, d2024_05_20=50, d2024_06_01=60, d2024_06_10=70)
    out = context.predictions(_races({"official_time_s": 2600}), vo2)
    row = out.iloc[0]
    assert (row["source"], row["basis"]) == ("vo2max", "VO2max 50 on 2024-05-20")
    assert row["diff_s"] == pytest.approx(2600 - row["predicted_s"])
    assert row["diff_pct"] == pytest.approx(row["diff_s"] / row["predicted_s"] * 100)
    assert context.prediction_text(row).endswith("ran 43:20: 4.9 % slower")


def test_vo2max_as_a_frame():
    frame = pd.DataFrame({"date": ["2024-05-20"], "value": [50]})
    assert context.predictions(_races({}), frame)["source"].tolist() == ["vo2max"]


def test_old_vo2max_falls_back_to_riegel():
    races = _races({"date": "2024-03-01", "official_time_s": 2530}, {})
    out = context.predictions(races, _vo2(d2024_03_02=50))       # 91 days before the second
    assert out["id"].tolist() == [2]                             # nothing to go on for the first
    assert out.iloc[0]["source"] == "riegel"
    assert out.iloc[0]["basis"] == "Riegel from 10 km 42:10"
    assert out.iloc[0]["predicted_s"] == pytest.approx(2530)


def test_riegel_takes_the_closest_distance_then_the_best_time():
    races = _races(
        {"date": "2024-01-01", "distance_km": 5.0, "official_time_s": 1000},
        {"date": "2024-02-01", "distance_km": 21.1, "official_time_s": 5700},
        {"date": "2024-03-01", "distance_km": 21.0, "official_time_s": 5600},
        {"date": "2022-01-01", "distance_km": 16.0, "official_time_s": 3000},     # too old
        {"date": "2024-04-01", "distance_km": 16.0, "type": "trail"},             # not road
        {"date": "2024-06-01", "distance_km": 16.0, "official_time_s": 4300},     # same day
        {"date": "2024-06-01", "distance_km": 15.0, "official_time_s": 4000})
    out = context.predictions(races).set_index("id")
    assert out.loc[7, "basis"] == "Riegel from 21 km 1:33:20"
    assert out.loc[7, "predicted_s"] == pytest.approx(5600 * (15 / 21) ** context.RIEGEL_EXPONENT)


@pytest.mark.parametrize("race", [
    {"type": "trail"}, {"status": "dnf"}, {"distance_km": 2.0}, {"distance_km": 50.0},
    {"official_time_s": float("nan")}, {"type": None}])
def test_which_races_are_predicted(race):
    assert context.predictions(_races(race), _vo2(d2024_05_20=50)).empty


def test_summary():
    frame = pd.DataFrame({"diff_pct": [-1.0, 2.0, 3.0, 6.0]})
    assert context.summary(frame) == {"n": 4, "median_diff_pct": 2.5, "share_faster": 0.25}


@pytest.mark.parametrize("empty", [None, pd.DataFrame()])
def test_empty_inputs(empty):
    assert list(context.conditions(empty, empty).columns) == list(context.CONDITION_COLUMNS)
    out = context.predictions(empty, empty)
    assert out.empty and list(out.columns) == list(context.PREDICTION_COLUMNS)
    assert context.summary(out) == {"n": 0, "median_diff_pct": None, "share_faster": None}
    assert context.prediction_text({}) == "" and context.conditions_text({}) == ""


def test_load_vo2max_is_empty_without_the_garmin_input(cfg):
    assert context.load_vo2max(replace(cfg, garmin_activities=None)).empty
