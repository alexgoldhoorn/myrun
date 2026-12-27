"""The race log's progress view, and one race placed in its context.

`build` computes everything once from the race frame and the activities; `render` draws the
Progress tab and `render_race` the lines under one race. No writes."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from myrun.races import context, progress
from myrun.races import tools as race_tools
from myrun.ui import cards, race_charts

PCT_CHOICES = {"Overall": "top_all_pct", "Gender": "top_gender_pct", "Category": "top_category_pct"}


def _nth_fastest(place: int) -> str:
    if place == 1:
        return "fastest"
    suffix = "th" if place % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(place % 10, "th")
    return f"{place}{suffix} fastest"


@dataclass
class Progress:
    races: pd.DataFrame
    history: pd.DataFrame        # progress.per_distance
    bests: pd.DataFrame
    editions: pd.DataFrame
    each_rank: pd.DataFrame
    yearly_rank: pd.DataFrame
    seasons: pd.DataFrame
    efforts: pd.DataFrame
    pacing: pd.DataFrame         # one row per race with split times
    start_loss: pd.DataFrame
    conditions: pd.DataFrame
    expected: pd.DataFrame       # from earlier race results (Riegel)
    by_vo2max: pd.DataFrame      # from the watch's VO2max


def pacing_frame(races: pd.DataFrame) -> pd.DataFrame:
    """The races whose split times give two segments or more, with their halves."""
    rows = []
    done = races[races["status"] == "done"] if len(races) else races
    for race in done.to_dict("records"):
        paced = progress.pacing(race)
        if paced and paced["verdict"]:
            rows.append({"id": race["id"], "date": race["date"], "name": str(race["name"]).strip(),
                         **{k: paced[k] for k in ("first_half_s", "second_half_s", "split_diff_s",
                                                  "fade_pct", "verdict")},
                         "split_diff_pct": paced["split_diff_s"] / paced["first_half_s"] * 100})
    return pd.DataFrame(rows, columns=["id", "date", "name", "first_half_s", "second_half_s",
                                       "split_diff_s", "split_diff_pct", "fade_pct", "verdict"])


def build(races: pd.DataFrame, acts: pd.DataFrame) -> Progress:
    each, yearly = progress.percentiles(races)
    return Progress(
        races=races, history=progress.per_distance(races), bests=progress.bests(races),
        editions=progress.editions(races), each_rank=each, yearly_rank=yearly,
        seasons=progress.seasons(races),
        efforts=progress.efforts(races).merge(races[["id", "type"]], on="id", how="left"),
        pacing=pacing_frame(races), start_loss=progress.start_loss(races),
        conditions=context.conditions(races, acts), expected=context.predictions(races),
        by_vo2max=context.predictions(races, context.vo2max_of(acts)).query("source == 'vo2max'"))


def _clock(seconds) -> str:
    return "" if pd.isna(seconds) else race_tools.clock(seconds)


def _pace(seconds_per_km) -> str:
    return "" if pd.isna(seconds_per_km) else race_tools.clock(seconds_per_km)


def _signed(seconds) -> str:
    """'+1:08', '-18 s', '' when missing."""
    if pd.isna(seconds):
        return ""
    if not round(seconds):
        return "same"
    total = int(round(abs(seconds)))
    text = f"{total} s" if total < 60 else race_tools.clock(total)
    return ("+" if seconds > 0 else "−") + text


def _pace_change(pct) -> str:
    return f"{'+' if pct > 0 else '−'}{abs(pct):.1f} % pace"


def _slower(pct) -> str:
    """'1.2 % slower' or '0.8 % faster', for a difference where above zero is slower."""
    return f"{abs(pct):.1f} % {'slower' if pct > 0 else 'faster'}"


def _table(frame: pd.DataFrame, config: dict | None = None) -> None:
    st.dataframe(frame, hide_index=True, column_config=config or {},
                 height=min(36 * (len(frame) + 1) + 2, 320))


def _pick(label: str, options: list[str], key: str, default: str | None = None) -> str:
    choice = st.segmented_control(label, options, default=default or options[0], key=key,
                                  label_visibility="collapsed")
    return choice or default or options[0]


# ---- the Progress tab ---------------------------------------------------------------------

def render(data: Progress) -> None:
    if data.races[data.races["status"] == "done"].empty:
        st.caption("Progress appears once the log has races run.")
        return
    _distances(data)
    _editions(data)
    _field(data)
    _pacing(data)
    _climb(data)
    _expected(data)
    _seasons(data)


def best_cards(bests: pd.DataFrame) -> list[tuple]:
    """Summary cards for the personal bests: the time, under it the race and, when this
    year's best is slower, this year's best. Tinted when the best was set this year."""
    items = []
    for best in bests.to_dict("records"):
        if pd.isna(best["time_s"]):
            continue
        under = f"{str(best['name']).strip()}, {best['date']:%Y}"
        if pd.notna(best["current_year_s"]) and best["current_year_s"] > best["time_s"]:
            under += f" · this year {_clock(best['current_year_s'])}"
        items.append((f"Best {best['distance']}", _clock(best["time_s"]), under,
                      1 if best["current_year_s"] == best["time_s"] else None))
    return items


def _distances(data: Progress) -> None:
    counts = data.history.groupby("distance").size()
    options = [d for d in counts.index[counts >= 2]]
    order = [label for label, _, _ in race_tools.BEST_DISTANCES]
    options.sort(key=order.index)
    if not options:
        return
    st.subheader("By distance")
    busiest = counts[options].idxmax()
    chosen = _pick("Distance", options, "mr-progress-distance", busiest)
    history = data.history[data.history["distance"] == chosen].sort_values("date")
    st.plotly_chart(race_charts.distance_history(history), key="mr-progress-distance-chart")
    st.caption("Road races with an official time. Higher is faster. "
               "A star is a personal best on that day.")
    recent = history.sort_values("date", ascending=False)
    _table(pd.DataFrame({
        "Date": recent["date"], "Time": recent["time_s"].map(_clock),
        "Pace": recent["pace_s_per_km"].map(_pace), "Race": recent["name"].str.strip(),
        "Behind PB": [("PB" if gap < 0.5 else _signed(gap)) for gap in recent["gap_to_best_s"]],
        "vs PB at the time": recent["gap_to_then_s"].map(_signed),
        "PB": ["PB" if best else "" for best in recent["is_best"]],
    }), {"Date": st.column_config.DateColumn(format="DD MMM YYYY")})


def _editions(data: Progress) -> None:
    if data.editions.empty:
        return
    st.subheader("Same race, year by year")
    latest = data.editions.sort_values("date").groupby("series").tail(1)
    overview = []
    for row in latest.sort_values("date", ascending=False).to_dict("records"):
        series = data.editions[data.editions["series"] == row["series"]]
        timed = series[series["time_s"].notna()]
        best = timed.loc[timed["pace_s_per_km"].idxmin()] if len(timed) else None
        change = (_signed(row["change_s"]) if pd.notna(row["change_s"]) else
                  "" if pd.isna(row["change_pct"]) else _pace_change(row["change_pct"]))
        overview.append({"Race": str(row["name"]).strip(), "Editions": len(series),
                         "Last": f"{row['date']:%Y}", "Time": _clock(row["time_s"]),
                         "vs previous": change,
                         "Fastest": "" if best is None else f"{best['date']:%Y} · {_clock(best['time_s'])}",
                         "series": row["series"]})
    overview = pd.DataFrame(overview)
    left, right = st.columns([3, 2])
    with left:
        picked = st.dataframe(
            overview.drop(columns="series"), hide_index=True, on_select="rerun",
            selection_mode="single-row", key="mr-progress-series",
            selection_default={"selection": {"rows": [0]}},
            height=min(36 * (len(overview) + 1) + 2, 320))
        st.caption("Pick a race to see its editions; in the chart higher is faster. A longer "
                   "or shorter course in one year is compared by pace, not by time.")
    rows = picked.selection.rows if picked is not None else []
    key = overview["series"].iloc[rows[0] if rows and rows[0] < len(overview) else 0]
    series = data.editions[data.editions["series"] == key]
    with right:
        st.markdown(f"**{str(series['name'].iloc[0]).strip()}**")
        if series["pace_s_per_km"].notna().sum() >= 2:
            st.plotly_chart(race_charts.edition_paces(series), key="mr-progress-series-chart")
        _table(pd.DataFrame({
            "Year": [f"{d:%Y}" for d in series["date"]], "km": series["distance_km"],
            "Time": series["time_s"].map(_clock), "Pace": series["pace_s_per_km"].map(_pace),
            "Top %": series["rank_pct"],
            "Change": [(_signed(s) if pd.notna(s) else "" if pd.isna(p) else _pace_change(p))
                       for s, p in zip(series["change_s"], series["change_pct"])],
        }), {"Top %": st.column_config.NumberColumn(format="%.1f"),
             "km": st.column_config.NumberColumn(format="%.1f")})


def _field(data: Progress) -> None:
    each = data.each_rank
    options = [label for label, column in PCT_CHOICES.items() if each[column].notna().sum() >= 2]
    if not options:
        return
    st.subheader("Position in the field")
    chosen = _pick("Ranking", options, "mr-progress-rank")
    st.plotly_chart(race_charts.field_position(each, data.yearly_rank, PCT_CHOICES[chosen]),
                    key="mr-progress-rank-chart")
    st.caption("Finishing position as a share of the finishers, so races of different sizes "
               "compare. Higher is better: the front of the field is at the top.")


def _pacing(data: Progress) -> None:
    paced = data.pacing
    if paced.empty:
        return
    st.subheader("Pacing")
    slower = int((paced["verdict"] == "positive").sum())
    faster = int((paced["verdict"] == "negative").sum())
    median = paced["split_diff_pct"].median()
    st.markdown(cards.strip_html([
        ("Races with split times", str(len(paced))),
        ("Second half slower", str(slower)), ("Second half faster", str(faster)),
        ("Even", str(len(paced) - slower - faster)),
        ("Median", "even halves" if abs(median) < 0.05 else
         f"second half {abs(median):.1f} % {'slower' if median > 0 else 'faster'}")]),
        unsafe_allow_html=True)
    st.plotly_chart(race_charts.split_difference(paced.sort_values("date")),
                    key="mr-progress-pacing-chart")
    st.caption("Second half against first half, from the timing mats, as a share of the first "
               "half. Above zero the race slowed down; the course profile plays a part.")


def _climb(data: Progress) -> None:
    efforts = data.efforts[data.efforts["effort_pace_s_per_km"].notna()]
    if len(efforts) < 2:
        return
    st.subheader("Trail and climb")
    st.plotly_chart(race_charts.effort_pace(efforts), key="mr-progress-effort-chart")
    st.caption(f"Effort pace counts every {progress.CLIMB_M_PER_EFFORT_KM} m of climb as one more "
               "kilometre, so hilly races of different length and climb share one scale. "
               "Higher is faster. It ignores the descent and the ground, so compare like "
               "with like.")
    recent = efforts.sort_values("date", ascending=False)
    _table(pd.DataFrame({
        "Date": recent["date"], "Time": recent["time_s"].map(_clock),
        "Effort pace": recent["effort_pace_s_per_km"].map(_pace),
        "Race": recent["name"].str.strip(), "km": recent["km"],
        "D+ m": recent["climb_m"], "m/km": recent["climb_per_km"],
        "Pace": recent["pace_s_per_km"].map(_pace),
    }), {"Date": st.column_config.DateColumn(format="DD MMM YYYY"),
         "km": st.column_config.NumberColumn(format="%.1f"),
         "D+ m": st.column_config.NumberColumn(format="%.0f"),
         "m/km": st.column_config.NumberColumn(format="%.0f")})


def expected_frame(data: Progress) -> pd.DataFrame:
    """The races with an expected time, with name, conditions and a line for the hover."""
    frame = data.expected.merge(data.races[["id", "name"]], on="id", how="left")
    frame = frame.merge(data.conditions, on="id", how="left")
    frame["name"] = frame["name"].astype(str).str.strip()
    frame["detail"] = [context.prediction_text(row) for row in frame.to_dict("records")]
    return frame


def _expected(data: Progress) -> None:
    frame = expected_frame(data)
    if len(frame) < 3:
        return
    st.subheader("Against the expected time")
    facts = context.summary(data.expected)
    items = [("Races compared", str(facts["n"])),
             ("Median race", f"{_slower(facts['median_diff_pct'])} than expected"),
             ("Faster than expected", f"{facts['share_faster'] * 100:.0f} % of races")]
    watch = context.summary(data.by_vo2max)
    if watch["n"]:
        items.append(("Against the watch's VO2max", _slower(watch["median_diff_pct"])))
    if len(data.start_loss):
        items.append(("Start line", f"{_signed(data.start_loss['loss_s'].median()).lstrip('+')} after the gun"))
    st.markdown(cards.strip_html(items), unsafe_allow_html=True)
    left, right = st.columns(2)
    left.plotly_chart(race_charts.against_expected(frame, "date"), key="mr-progress-expected-date")
    if frame["temp_c"].notna().sum() >= 3:
        right.plotly_chart(race_charts.against_expected(frame, "temp_c"),
                           key="mr-progress-expected-temp")
    text = ("The expected time comes from the best road race of the year before, scaled to the "
            f"distance (Riegel, exponent {context.RIEGEL_EXPONENT}). Higher is faster: a race below the "
            "line was slower than that. The right-hand chart sets it against the temperature "
            "at the start.")
    if watch["n"]:
        text += (" Read as a race time, the watch's VO2max is typically "
                 f"{abs(watch['median_diff_pct']):.0f} % "
                 f"{'faster' if watch['median_diff_pct'] > 0 else 'slower'} than the race run: "
                 "take that off before trusting it for a goal.")
    st.caption(text)


def _seasons(data: Progress) -> None:
    if data.seasons.empty:
        return
    st.subheader("Seasons")
    seasons = data.seasons.sort_values("year", ascending=False)
    _table(pd.DataFrame({
        "Year": seasons["year"].astype(int).astype(str), "Races": seasons["races"].astype(int),
        "km raced": seasons["km"], "Road": seasons["road"].astype(int),
        "Trail": seasons["trail"].astype(int), "Personal bests": seasons["bests"].astype(int),
        "Median top %": seasons["median_rank_pct"],
    }), {"km raced": st.column_config.NumberColumn(format="%.0f"),
         "Median top %": st.column_config.NumberColumn(format="%.1f")})


# ---- one race -----------------------------------------------------------------------------

def race_items(data: Progress, race_id: int) -> list[tuple[str, str]]:
    """'label: value' pairs placing one race in the log: its distance, earlier editions,
    pacing, climb, the expected time, the start line and the weather. Empty when the race
    has none of them."""
    items = []
    mine = data.history[data.history["id"] == race_id]
    if len(mine):
        here = mine.iloc[0]
        group = data.history[data.history["distance"] == here["distance"]]
        place = int((group["time_s"] < here["time_s"]).sum()) + 1
        text = f"{_nth_fastest(place)} of {len(group)}"
        if here["gap_to_best_s"] >= 0.5:
            text += f", {_signed(here['gap_to_best_s'])} on the best"
        if pd.notna(here["best_before_s"]) and round(here["gap_to_then_s"]) < 0:
            text += f", a best by {_signed(here['gap_to_then_s']).lstrip('−')} on the day"
        items.append((f"At {here['distance'].lower()}", text))
    series = data.editions[data.editions["series"].isin(
        data.editions.loc[data.editions["id"] == race_id, "series"])]
    me = series[series["id"] == race_id]
    if len(me) and len(series) > 1:
        row = me.iloc[0]
        text = f"{len(series)} editions"
        if pd.notna(row["change_s"]):
            text += f", {_signed(row['change_s'])} on the one before"
        elif pd.notna(row["change_pct"]):
            text += f", {row['change_pct']:+.1f} % per km on the one before"
        if row["is_best_edition"]:
            text += ", the fastest"
        items.append(("This race", text))
    paced = data.pacing[data.pacing["id"] == race_id]
    if len(paced):
        row = paced.iloc[0]
        items.append(("Halves", f"{_clock(row['first_half_s'])} and {_clock(row['second_half_s'])} "
                                f"({_signed(row['split_diff_s'])})"))
    climbed = data.efforts[(data.efforts["id"] == race_id)
                           & data.efforts["effort_pace_s_per_km"].notna()]
    if len(climbed):
        items.append(("Effort pace", f"{_pace(climbed['effort_pace_s_per_km'].iloc[0])} /km"))
    expected = data.expected[data.expected["id"] == race_id]
    if len(expected):
        row = expected.iloc[0]
        items.append(("Expected", f"{_clock(row['predicted_s'])} ({row['diff_pct']:+.1f} %)"))
    loss = data.start_loss[data.start_loss["id"] == race_id]
    if len(loss):
        items.append(("Start line", f"{_signed(loss['loss_s'].iloc[0]).lstrip('+')} after the gun"))
    weather = data.conditions[data.conditions["id"] == race_id]
    if len(weather):
        items.append(("Conditions", context.conditions_text(weather.iloc[0])))
    return items


def render_race(data: Progress, race: dict) -> None:
    """Under one race: the strip of `race_items`, and the pace per segment when three or
    more are known (two are the halves, already in the strip)."""
    items = race_items(data, int(race["id"]))
    if items:
        st.markdown(cards.strip_html(items), unsafe_allow_html=True)
    paced = progress.pacing(race)
    if paced and len(paced["segments"]) >= 3:
        st.plotly_chart(race_charts.segment_paces(paced["segments"]),
                        key=f"mr-race-segments-{int(race['id'])}")


__all__ = ["Progress", "build", "render", "render_race", "race_items", "pacing_frame",
           "expected_frame", "best_cards"]
