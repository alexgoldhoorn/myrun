"""Race plan: three goal times for a race, the pace per part for each, and a PacePro plan."""

import json
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from myrun.races import compare, match, pacepro, planner, store
from myrun.races.tools import clock, pace
from myrun.routes import store as route_store
from myrun.routes import terrain
from myrun.ui import cards, common, race_charts, race_progress

NEAR_KM = 0.10          # chosen: a saved route within 10 % of the distance can be the course
SLOW_ANSWER = timedelta(minutes=3)

cfg = common.setup("Race plan")
acts = common.load_activities(cfg)
states = common.cached("input_states", cfg)
common.banner(states)
st.title("Race plan")
if acts.empty:
    st.info("No activities in the database yet: planning works, but climbs are not weighted by "
            "your own runs.")

if not store.enabled(cfg):
    st.caption("Needs the race log: set `races.dir` in the config (see the README).")
    common.footer(acts, states)
    st.stop()


def _clock(seconds) -> str:
    return "" if seconds is None or pd.isna(seconds) else clock(seconds)


def _pace(seconds) -> str:
    return "" if seconds is None or pd.isna(seconds) else pace(seconds, 1).removesuffix("/km")


def _finish() -> None:
    common.footer(acts, states)
    st.stop()


flash = st.session_state.pop("mr-plan-flash", None)
if flash:
    st.success(flash)

races = store.table(cfg)
today = pd.Timestamp.now().normalize()
planned = races[(races["status"] == "planned") & (races["date"] >= today)].sort_values("date")

# ---- which race --------------------------------------------------------------------------
with st.expander("Add a race", expanded=planned.empty and "race" not in st.query_params):
    # a new form after each race added: cleared then, and only then
    with st.form(f"mr-plan-add-{st.session_state.setdefault('mr-plan-added', 0)}"):
        c1, c2, c3 = st.columns([3, 2, 2])
        new_name = c1.text_input("Name")
        new_date = c2.date_input("Date", value=today.date() + timedelta(days=28), format="YYYY-MM-DD")
        new_type = c3.selectbox("Type", store.TYPES)
        c4, c5, c6 = st.columns(3)
        new_km = c4.text_input("Distance (km)", placeholder="10, 21.1, 42.2")
        new_climb = c5.text_input("Climb (m)")
        new_start = c6.text_input("Start (HH:MM)")
        if st.form_submit_button("Add"):
            try:
                added = store.add(cfg, {"name": new_name, "date": new_date, "type": new_type,
                                        "distance_km": new_km, "elevation_m": new_climb,
                                        "start_time": new_start,
                                        # today's race too: it is only just being planned
                                        "status": "planned" if new_date >= today.date() else "done"})
            except store.RaceLogError as exc:
                st.error(str(exc))
            else:
                match.fill(cfg, added)                 # a race of today may have its run already
                st.session_state["mr-plan-flash"] = f"Added {new_name} to the race log."
                st.session_state["mr-plan-added"] += 1
                st.query_params["race"] = str(added)
                st.session_state.pop("mr-plan-race", None)
                st.rerun()

choices = planned["id"].astype(int).tolist()
wanted = st.query_params.get("race", "")
if wanted.isdigit() and int(wanted) in set(races["id"]) and int(wanted) not in choices:
    choices.append(int(wanted))                        # a race already run, from its link
if not choices:
    st.info("No race ahead in the race log. Add one above.")
    _finish()
by_id = races.set_index("id")
# A first value goes in as the widget's own default, here and for the goal times. Set through
# the session state it is sent once, and lost when a rerun cuts off the first run.
race_id = st.selectbox(
    "Race", choices, key="mr-plan-race",
    index=choices.index(int(wanted)) if wanted.isdigit() and int(wanted) in choices else 0,
    format_func=lambda i: f"{str(by_id.at[i, 'name']).strip()}, {by_id.at[i, 'date']:%a %d %b %Y}")
if st.query_params.get("race") != str(race_id):
    st.query_params["race"] = str(race_id)
race = store.get(cfg, race_id)
saved = store.plan(cfg, race_id)
known_km = None if store.is_empty(race["distance_km"]) else float(race["distance_km"])
plan = planner.merged(saved, known_km)


def _key(name: str) -> str:
    return f"mr-plan-{name}-{race_id}"


# ---- the course --------------------------------------------------------------------------
c1, c2, c3 = st.columns([1, 2, 1])
distance = c1.number_input("Distance (km)", min_value=0.0, max_value=300.0, step=0.1, format="%.2f",
                           value=float(plan["distance_km"] or 0.0), key=_key("km"))
if not distance:
    st.info("Give the distance of the race to plan it.")
    _finish()

routes = route_store.list_all(cfg)
near = routes[(pd.to_numeric(routes["distance_km"], errors="coerce") / distance - 1).abs() <= NEAR_KM]
route_names = {r.folder: f"{r.name} · {r.distance_km:.1f} km, {r.d_plus_m or 0:.0f} m up, {r.created:%b %Y}"
               for r in near.itertuples()}
options = [None, *planner.by_likeness(str(race["name"]), {r.folder: r.name for r in near.itertuples()})]
route = c2.selectbox(
    "Course", options, key=f"{_key('route')}-{distance:g}",
    index=options.index(plan["route"]) if plan["route"] in options else 0,
    format_func=lambda f: "Flat, no profile" if f is None else route_names[f],
    help="A saved route analysis of about this distance: an earlier edition, or a GPX you "
         "analyzed on the Analysis page. Its climbs then get slower paces.")
cut = plan["parts"] if saved else planner.default_parts(distance)
choice = c3.selectbox("Parts", planner.PART_CHOICES, key=f"{_key('parts')}-{distance:g}",
                      index=planner.PART_CHOICES.index(cut))
marks = plan["marks"]
if choice == "My own":
    marks = st.text_area("Where the parts end, one per line: km and name", value=marks, height=120,
                         key=_key("marks"), placeholder="5 Aid station\n8.5 Foot of the climb\n10 Top")

points, curve = None, None
if route:
    try:
        points = route_store.load(route, cfg).points
    except (OSError, ValueError):
        points = None
    if points is None or points.empty:
        st.warning("This route has no saved profile. Analyze it again on the Analysis page.")
try:
    if points is not None and len(points):
        curve = terrain.load_curve(cfg)
        factors = terrain.point_factors(points, terrain.load_learned(cfg))["factor"]
        course = planner.route_course(points, distance, curve, factors)
    else:
        course = planner.flat_course(distance)
    table = planner.parts(distance, choice, marks)
except planner.PlanError as exc:
    st.error(str(exc))
    _finish()
hills = planner.climbs(course, table)
climb = planner.total_climb(course) if hills is not None else race["elevation_m"]
if hills is not None:
    st.caption("Climbs and descents are weighted with "
               + ("your own grade curve, learned from your runs." if curve is not None else
                  "km-effort: 100 m of climb counts as one more kilometre."))
elif climb and climb / distance >= 5:
    st.caption(f"The race climbs {climb:.0f} m, but without a course the parts are paced as if "
               "flat. Pick one above to slow the climbs down.")

# ---- three goals -------------------------------------------------------------------------
st.subheader("Goals")
suggestion = planner.suggest(races[races["id"] != race_id], distance, climb, race["type"])
same_race = saved is not None and plan["distance_km"] == distance


def _slot(goal: str, what: str) -> str:
    return f"{_key(what)}-{goal}-{distance:g}"


def _time_key(goal: str) -> str:
    """Another key, so a fresh box, each time the page itself puts in another time."""
    return f"{_slot(goal, 'time')}-{st.session_state.get(_slot(goal, 'turn'), 0)}"


def _fill_in(goal: str, text: str) -> None:
    st.session_state[_slot(goal, "turn")] = st.session_state.get(_slot(goal, "turn"), 0) + 1
    st.session_state[_slot(goal, "filled")] = text


def _use_suggestion(times: dict) -> None:
    for goal in planner.GOALS:
        _fill_in(goal, clock(times[goal]))


goals, problems = {}, []
pins = st.session_state.setdefault(
    _key("pins"), {g: dict(plan["goals"][g]["paces"]) for g in planner.GOALS})
goal_columns = st.columns(3)
for goal, column in zip(planner.GOALS, goal_columns):
    before = plan["goals"][goal]
    start = before["time_s"] if same_race else (suggestion or {}).get(goal)
    filled = st.session_state.setdefault(_slot(goal, "filled"), _clock(start))
    # a time still as it was suggested follows a new suggestion (another course); a typed one stays
    if not same_race and filled != _clock(start) and st.session_state.get(_time_key(goal)) == filled:
        _fill_in(goal, _clock(start))
    typed = column.text_input(f"{goal}, {planner.GOAL_TEXT[goal]}", placeholder="h:mm:ss",
                              value=st.session_state[_slot(goal, "filled")], key=_time_key(goal))
    faster = column.slider("Second half faster by (%)", -4.0, 4.0, float(before["finish_pct"]), 0.5,
                           format="%.1f",
                           key=f"{_key('finish')}-{goal}",
                           help="0 is an even effort. Above 0 you start easier and speed up, "
                                "below 0 you plan to slow down.")
    try:
        seconds = planner.parse_time(typed)
    except planner.PlanError as exc:
        column.error(str(exc))
        seconds = None
    goals[goal] = {"time_s": seconds, "finish_pct": faster, "paces": pins[goal]}
if suggestion:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Suggested: " + ", ".join(f"{g} {clock(suggestion[g])}" for g in planner.GOALS)
                   + f". From {suggestion['basis']}.")
        if any(st.session_state[_time_key(g)] != clock(suggestion[g]) for g in planner.GOALS):
            st.button("Use these times", on_click=_use_suggestion, type="tertiary",
                      args=(suggestion,))
else:
    st.caption("No suggestion: the race log has no result of the last year to work from"
               + (", or this race has no climb to compare by." if climb is None else "."))

# ---- paces per part ----------------------------------------------------------------------
st.subheader("Paces per part")
hold = st.toggle("Keep the total time when I change a pace", value=bool(plan["hold_total"]),
                 key=_key("hold"),
                 help="On: the other parts take up the difference. Off: the total time changes.")


def _forget_paces() -> None:
    st.session_state[_key("pins")] = {g: {} for g in planner.GOALS}
    st.session_state[_key("nonce")] += 1


def _set_by_you() -> None:
    """The paces set by hand, also of a goal they make impossible, and the way to drop them."""
    names = dict(zip(planner.pin_keys(table), table["part"]))
    by_hand = [f"{g} {names[k]} at {_pace(pins[g][k])}" for g in planner.GOALS if goals[g]["time_s"]
               for k in names if k in pins[g]]
    if by_hand:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption("Set by you: " + "; ".join(by_hand) + ".")
            st.button("Work out all paces again", on_click=_forget_paces, type="tertiary")
    else:
        st.caption("Type in a pace column to set the pace of a part yourself.")


st.session_state.setdefault(_key("nonce"), 0)
schedules = {}
for goal, column in zip(planner.GOALS, goal_columns):
    if not goals[goal]["time_s"]:
        continue
    try:
        done = planner.schedule(course, table, goals[goal], hold)
    except planner.PlanError as exc:
        problems.append(f"{goal}: {exc}.")
        continue
    schedules[goal] = done
    half = float(done.at(distance / 2))
    text = f"{pace(done.total_s, distance)} on average, halves {clock(half)} and {clock(done.total_s - half)}"
    if abs(done.total_s - goals[goal]["time_s"]) >= 1:
        text = f"**Your paces make it {clock(done.total_s)}**, " + text
    column.caption(text)
for problem in problems:
    st.error(problem)
if not schedules:
    if problems:
        _set_by_you()
    else:
        st.info("Give at least one goal time as h:mm:ss.")
    _finish()
order = [schedules[g].total_s for g in planner.GOALS if g in schedules]
if order != sorted(order):
    st.warning("The goals are not in order: A should be the fastest and C the slowest.")

view = pd.DataFrame({"part": table["part"]})
if choice == "My own":                                 # the other parts carry their km as a name
    view["to_km"], view["km"] = table["to_km"], table["km"]
if hills is not None:
    view["d_plus"], view["d_minus"] = hills["d_plus_m"], hills["d_minus_m"]
for goal, done in schedules.items():
    split = planner.splits(done, table["to_km"])
    view[f"pace_{goal}"] = split["pace_s"].map(_pace)
    view[f"at_{goal}"] = split["cum_s"].map(_clock)

editor = f"{_key('table')}-{st.session_state[_key('nonce')]}"


def _paces_changed(key: str, parts: list[str]) -> None:
    """Keep the typed paces as set by hand; an emptied cell is worked out again."""
    for position, cells in st.session_state[key]["edited_rows"].items():
        for column_name, value in cells.items():
            goal = column_name.removeprefix("pace_")
            try:
                seconds = planner.parse_pace(value)
            except planner.PlanError as exc:
                st.session_state["mr-plan-typo"] = str(exc)
                continue
            where = parts[int(position)]
            if seconds is None:
                st.session_state[_key("pins")][goal].pop(where, None)
            else:
                st.session_state[_key("pins")][goal][where] = seconds
    st.session_state[_key("nonce")] += 1               # a fresh table, with the new numbers


typo = st.session_state.pop("mr-plan-typo", None)
if typo:
    st.error(typo)
config = {"part": "Part", "km": st.column_config.NumberColumn("km", format="%.2f"),
          "to_km": st.column_config.NumberColumn("At km", format="%.2f"),
          "d_plus": st.column_config.NumberColumn("D+ m", format="%.0f"),
          "d_minus": st.column_config.NumberColumn("D- m", format="%.0f")}
for goal in schedules:
    config[f"pace_{goal}"] = st.column_config.TextColumn(
        f"{goal} pace", help="min/km. Type another pace to set it; empty it to work it out again.")
    config[f"at_{goal}"] = st.column_config.TextColumn(f"{goal} clock", help="Race time at the end of the part")
st.data_editor(view, hide_index=True, key=editor, column_config=config,
               disabled=[c for c in view if not c.startswith("pace_")],
               height=min(35 * (len(view) + 1) + 3, 820),
               on_change=_paces_changed, args=(editor, planner.pin_keys(table)))
_set_by_you()

if choice != "Every km":
    with st.expander("Every kilometre"):
        ends = planner.km_ends(distance)
        each = pd.DataFrame({"km": ends})
        for goal, done in schedules.items():
            split = planner.splits(done, ends)
            each[f"{goal} pace"] = split["pace_s"].map(_pace)
            each[f"{goal} clock"] = split["cum_s"].map(_clock)
        st.dataframe(each, hide_index=True,
                     column_config={"km": st.column_config.NumberColumn("km", format="%.2f")})

# ---- save --------------------------------------------------------------------------------
try:                                                   # the link is typed further down the page
    typed_course = pacepro.course_id(st.session_state.get(_key("pp-course"), plan["garmin_course"] or ""))
except planner.PlanError:
    typed_course = plan["garmin_course"]
now = {"distance_km": distance, "parts": choice, "marks": marks, "route": route,
       "garmin_course": typed_course, "hold_total": hold,
       "goals": {g: {**goals[g], "paces": dict(pins[g]),
                     "total_s": schedules[g].total_s if g in schedules else None}
                 for g in planner.GOALS}}


def _save(values: dict) -> None:
    store.save_plan(cfg, race_id, values)
    store.update(cfg, race_id, {"distance_km": values["distance_km"]}, only_empty=True)
    for goal in planner.GOALS:                         # what a box starts with when it comes back
        st.session_state[_slot(goal, "filled")] = _clock(values["goals"][goal]["time_s"])


with st.container(horizontal=True, vertical_alignment="center"):
    if st.button("Save plan", type="primary", key=_key("save")):
        _save(now)
        st.session_state["mr-plan-flash"] = "Plan saved."
        st.rerun()
    headers = {"part": "Part", "to_km": "At km", "d_plus": "D+ m", "d_minus": "D- m",
               **{f"pace_{g}": f"{g} pace" for g in schedules}, **{f"at_{g}": f"{g} clock" for g in schedules}}
    st.download_button("Plan (CSV)", view.round(2).rename(columns=headers).to_csv(index=False),
                       file_name=f"race-plan-{race['date']}.csv", mime="text/csv")
    if saved is None or json.loads(json.dumps(now)) != saved:
        st.caption("Not saved yet." if saved is None else "Changed since you saved it.")

# ---- against earlier races ---------------------------------------------------------------
found = compare.earlier(races, race, distance, climb)
if len(found):
    st.subheader("Against earlier races")
    runs = found.set_index("id")
    against = st.multiselect(
        "Earlier races", runs.index.tolist(), key=f"{_key('against')}-{distance:g}",
        default=compare.first_choice(found, distance), max_selections=compare.SHOWN,
        format_func=lambda i: f"{runs.at[i, 'name']} {runs.at[i, 'date']:%Y}, {clock(runs.at[i, 'time_s'])}",
        help="At first: the last editions of this race and your best at about this distance.")
    rows, recordings = [], {}
    for i in against:
        run = runs.loc[i]
        # the goals come first: on a phone the last columns are off the screen
        rows.append({"Race": f"{run['name']} {run['date']:%Y}", "Time": clock(run["time_s"]),
                     **{g: race_progress._signed(done.total_s - run["scaled_s"])
                        for g, done in schedules.items()},
                     "Scaled": _clock(run["scaled_s"]),
                     "Pace": pace(run["time_s"], run["km"]).removesuffix("/km"),
                     "km": f"{run['km']:g}",
                     "D+ m": "" if pd.isna(run["climb_m"]) else f"{run['climb_m']:.0f}"})
        if run["activity_id"]:
            stream = common.cached("streams", cfg, run["activity_id"])
            each = compare.part_paces(compare.recorded(stream, run["km"], run["time_s"]), table)
            if each is not None:
                label = f"{run['name']} {run['date']:%Y}"
                if label in recordings:                    # the same name twice in one year
                    label = f"{run['name']} {run['date']:%d %b %Y}"
                recordings[label] = list(each)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "Scaled": st.column_config.TextColumn(
                help="That result on this distance and, where both are known, this climb."),
            **{g: st.column_config.TextColumn(f"Goal {g}", help="Against the scaled time. "
                                              "Minus: the goal is faster.") for g in schedules}})
        st.caption("The goals against each result, scaled to this distance and climb: minus is faster.")
    if recordings:
        shown = st.segmented_control("Goal in the chart", list(schedules), default=next(iter(schedules)),
                                     key=_key("against-goal")) or next(iter(schedules))
        lines = [(f"Goal {shown}", planner.splits(schedules[shown], table["to_km"])["pace_s"].tolist()),
                 *recordings.items()]
        st.plotly_chart(race_charts.plan_paces(table["part"].tolist(), lines), key=_key("against-chart"))
        st.caption("Higher is faster. Earlier races as your watch recorded them, stretched to the "
                   "official distance and time.")
        with st.expander("Paces as a table"):
            st.dataframe(pd.DataFrame({"Part": table["part"], **{n: [_pace(p) for p in v] for n, v in lines}}),
                         hide_index=True)
    elif rows:
        st.caption("No pace per part: none of these races has a recording of about this distance "
                   "that matches its result.")

# ---- PacePro -----------------------------------------------------------------------------
st.subheader("Garmin PacePro")
c1, c2, c3 = st.columns([1, 1, 2])
chosen = c1.segmented_control("Goal", list(schedules), default=next(iter(schedules)),
                              key=_key("pp-goal")) or next(iter(schedules))
split_choice = c2.selectbox("Splits", pacepro.SPLIT_CHOICES, key=_key("pp-splits"),
                            help="What the watch counts down: every kilometre, or your parts.")
course_text = c3.text_input(
    "Garmin course link (optional)", key=_key("pp-course"),
    value=f"https://connect.garmin.com/app/course/{plan['garmin_course']}" if plan["garmin_course"] else "",
    help="Open the course in Garmin Connect and copy its address. The plan is then tied to the "
         "course, and stretched to its measured length.")
try:
    garmin_course = pacepro.course_id(course_text)
except planner.PlanError as exc:
    st.error(str(exc))
    _finish()
per_km = split_choice == pacepro.SPLIT_CHOICES[0]
body = pacepro.payload(race, chosen, schedules[chosen],
                       planner.km_ends(distance) if per_km else table["to_km"],
                       per_km=per_km, garmin_course=garmin_course)
summary = body["paceBandSummary"]
st.caption(f"\"{summary['name']}\", {len(body['paceBandSplits'])} splits.")
if cfg.pacepro:
    if st.button("Make PacePro plan", key=_key("pp-make"),
                 help="Saves this plan and creates it in your Garmin Connect account."):
        _save({**now, "garmin_course": garmin_course})
        pacepro.request(cfg, race_id, chosen, body)
        st.rerun()

    waiting = pacepro.status(cfg, race_id, chosen)["state"] == "waiting"

    @st.fragment(run_every=2 if waiting else None)
    def _answer(goal: str) -> None:
        answer = pacepro.status(cfg, race_id, goal)
        if waiting and answer["state"] != "waiting":
            st.rerun()                                 # answered: stop asking every 2 seconds
        if answer["state"] == "waiting":
            if datetime.now() - answer["since"] > SLOW_ANSWER:
                st.warning(f"No answer since {answer['since']:%a %H:%M}: the job that sends PacePro "
                           "plans to Garmin does not seem to run.")
            else:
                st.info("Making the plan in Garmin Connect…")
        elif answer["state"] == "failed":
            st.error(f"Garmin Connect did not take the plan: {answer.get('error', 'no reason given')}")
        elif answer["state"] == "done":
            st.success(f"Plan {goal} is in Garmin Connect since {str(answer.get('at', ''))[:16].replace('T', ' ')}. "
                       "Open it there and choose Send to Device to get it on your watch. "
                       "Making it again adds another one.")
            st.markdown(cards.links_html([("Open in Garmin Connect", answer.get("url"))]),
                        unsafe_allow_html=True)

    _answer(chosen)
else:
    st.download_button("PacePro plan (JSON)", json.dumps(body, indent=1, ensure_ascii=False),
                       file_name=f"pacepro-{race['date']}-{chosen}.json", mime="application/json")
    st.caption("This is the form Garmin Connect stores its own PacePro plans in. Connect has no "
               "import button for it; see the README to have a job of yours send it.")

st.markdown(cards.page_link_html("Race in the log", "Races", {"race": str(race_id)}),
            unsafe_allow_html=True)
common.footer(acts, states)
