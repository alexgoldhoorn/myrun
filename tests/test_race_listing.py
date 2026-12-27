from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from myrun.config import load_config
from myrun.races import listing, store
from myrun.ui import cards, theme
from tests.fixture import build_fixture

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    db = build_fixture(tmp_path / "strava.db", date.today())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"strava_db": str(db), "cache_dir": str(tmp_path / "cache"),
                                    "races": {"dir": str(tmp_path / "races")}}))
    monkeypatch.setenv("MYRUN_CONFIG", str(path))
    return load_config(path)


def _add(cfg, name, day, km=10, type="road", **values):
    return store.add(cfg, {"name": name, "date": day, "distance_km": km, "type": type, **values})


@pytest.mark.parametrize("km, group", [(5, "5 km"), (10.4, "10 km"), (21.1, "Half"),
                                       (42.2, "Marathon"), (16, "Other"), (float("nan"), "Other")])
def test_distance_group(km, group):
    assert listing.distance_group(km) == group


@pytest.mark.parametrize("pct, band", [(0.1, 1), (10, 1), (10.01, 2), (25, 2), (50, 3), (50.1, 4),
                                       (float("nan"), None), (None, None)])
def test_pct_band(pct, band):
    assert listing.pct_band(pct) == band


def test_personal_bests_are_judged_on_the_day(cfg):
    first = _add(cfg, "First", "2024-01-01", official_time_s="45:00")
    slower = _add(cfg, "Slower", "2024-02-01", official_time_s="46:00")
    better = _add(cfg, "Better", "2024-03-01", official_time_s="44:00")
    equal = _add(cfg, "Equal", "2024-04-01", official_time_s="44:00")
    _add(cfg, "Trail", "2024-05-01", type="trail", official_time_s="40:00")
    _add(cfg, "Watch only", "2024-06-01", watch_time_s="40:00")
    _add(cfg, "Unfinished", "2024-07-01", status="dnf", official_time_s="30:00")
    _add(cfg, "Odd distance", "2024-08-01", km=7, official_time_s="28:00")
    half = _add(cfg, "Half", "2024-09-01", km=21.1, official_time_s="1:40:00")
    assert listing.pb_ids(store.table(cfg)) == {first, better, half}
    assert slower and equal


def test_narrow(cfg):
    _add(cfg, "Ten", "2024-01-01")
    _add(cfg, "Trail", "2024-02-01", km=16, type="trail", status="dnf")
    _add(cfg, "Missed", "2024-03-01", status="dns")
    _add(cfg, "Ahead", date.today() + timedelta(days=30), km=21.1)
    races = store.table(cfg)

    def names(**choice):
        return set(listing.narrow(races, **choice)["name"])

    assert names() == {"Ten", "Trail", "Missed", "Ahead"}
    assert names(status=None) == names(status="All") == names()
    assert names(status="Run") == {"Ten", "Trail"}
    assert names(status="Planned") == {"Ahead"}
    assert names(types=["trail"]) == {"Trail"}
    assert names(groups=["Half", "Other"]) == {"Trail", "Ahead"}
    assert names(groups=["10 km"], status="Run") == {"Ten"}


def _table(cfg):
    _add(cfg, "Quick", "2024-01-01", km=2, official_time_s="9:59", elevation_m=0)
    _add(cfg, " Ten ", "2024-02-01", official_time_s="42:41", rank_all=123, total_all=4567,
         rank_gender=20, total_gender=100)
    _add(cfg, "Watch", "2024-03-01", km=16, type="trail", watch_time_s="1:39:48", rank_all=7)
    _add(cfg, "Quit", "2024-04-01", status="dnf", watch_time_s="20:00")
    _add(cfg, "Ahead", date.today() + timedelta(days=30))
    races = store.table(cfg)
    return listing.frame(races, listing.pb_ids(races))


def test_frame_keeps_numbers_that_sort_by_value(cfg):
    frame = _table(cfg)
    assert list(frame["name"]) == ["Quick", "Ten", "Watch", "Quit", "Ahead"]
    assert frame.sort_values("time_s")["name"].tolist()[:3] == ["Quick", "Ten", "Watch"]
    assert frame["time_s"].isna().tolist() == [False, False, False, True, True]
    assert frame["pace_s"].isna().tolist() == [False, False, True, True, True]
    assert frame["watch"].tolist() == [False, False, True, False, False]
    assert frame.loc[1, "rank_pct"] == 2.69 and frame.loc[1, "rank_gender_pct"] == 20.0


@pytest.mark.parametrize("dark", [False, True])
def test_styled_shows_the_values_and_colours_them(cfg, dark):
    html = listing.styled(_table(cfg), dark).to_html()
    for text in ("9:59", "PB 42:41", "4:16", "123 / 4567", "2.7", "20.0", "1:39:48 (watch)",
                 "DNF", "planned"):
        assert f">{text}</td>" in html
    mode = 1 if dark else 0
    for name in ("band1", "band2", "pb", "type-trail", "muted"):
        assert theme.COLOURS[name][mode] in html


def test_styled_keeps_the_data_numeric(cfg):
    data = listing.styled(_table(cfg), False).data
    assert list(data.columns) == list(listing.COLUMNS)
    assert pd.api.types.is_float_dtype(data["time_s"]) and pd.api.types.is_float_dtype(data["rank"])
    assert data["time_s"].max() == listing.NOT_RUN
    assert (data[list(listing.PCT_COLUMNS)].max() == listing.NO_RANK).all()   # unranked sort last
    assert ">1000000000" not in listing.styled(_table(cfg), False).to_html()
    assert pd.isna(data.loc[0, "elevation_m"])                    # no climb is left blank


def test_cards_may_carry_a_line_under_the_value():
    html = cards.summary_html([("Rank", "4 / 9", "top 44.4 %", 3), ("Pace", "4:00/km")])
    assert '<span class="mr-band mr-band-3">top 44.4 %</span>' in html
    assert html.count("mr-band ") == 1


def _page(race: int | None = None) -> AppTest:
    at = AppTest.from_file(str(ROOT / "app" / "views" / "races.py"), default_timeout=60)
    if race is not None:
        at.query_params["race"] = str(race)
    at.run()
    assert not at.exception
    return at


def _count(at: AppTest) -> str:
    return next(str(c.value) for c in at.caption if str(c.value).endswith(" races"))


def test_page_filters_and_resets(cfg):
    ten = _add(cfg, "Town 10K", "2024-01-01", official_time_s="45:00", rank_all=5, total_all=50)
    _add(cfg, "Hill run", "2024-02-01", km=16, type="trail", official_time_s="1:30:00")
    at = _page()
    assert _count(at) == "2 of 2 races"
    at.text_input(key="mr-flt-query").set_value("town")
    at.run()
    assert _count(at) == "1 of 2 races" and at.header[0].value == "Town 10K"
    assert any("top 10.0 %" in str(m.value) for m in at.markdown)
    at.run()
    assert _count(at) == "1 of 2 races"                             # survives a rerun
    next(b for b in at.button if b.label == "Reset filters").click()
    at.run()
    assert not at.exception and _count(at) == "2 of 2 races" and ten


def test_page_clears_filters_that_hide_the_race_in_the_url(cfg):
    ten = _add(cfg, "Town 10K", "2024-01-01")
    hill = _add(cfg, "Hill run", "2024-02-01", type="trail")
    at = _page(hill)
    at.text_input(key="mr-flt-query").set_value("town")
    at.run()                                    # filtering away the open race keeps the filter
    assert _count(at) == "1 of 2 races" and at.query_params["race"] in (str(ten), [str(ten)])
    at.query_params["race"] = str(hill)         # a link to the hidden race
    at.run()
    assert _count(at) == "2 of 2 races" and at.header[0].value == "Hill run"
