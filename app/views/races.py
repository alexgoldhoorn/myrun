"""Races: the race log. Every race run or planned, with results, links and diplomas."""

import hashlib

import pandas as pd
import streamlit as st

from myrun import fmt
from myrun.races import listing, match, planner, progress, store
from myrun.races import tools as race_tools
from myrun.ui import cards, common, race_progress

cfg = common.setup("Races")
acts = common.load_activities(cfg)
states = common.cached("input_states", cfg)
common.banner(states)
st.title("Races")
if acts.empty:
    st.info("No activities in the database yet: the race log works, but nothing can be filled "
            "from the watch.")

if not store.enabled(cfg):
    st.caption("Needs the race log: set `races.dir` in the config (see the README).")
    common.footer(acts, states)
    st.stop()

def _done(message: str, race_id: int | None = None) -> None:
    """After a change: keep the message for the next run, select the race, start over."""
    st.session_state["mr_races_flash"] = message
    if race_id is not None:
        st.query_params["race"] = str(race_id)
    for key in [k for k in st.session_state if str(k).startswith("mr_races-")]:
        del st.session_state[key]
    st.session_state.pop("mr_races_last", None)    # filters that hide the race are reset
    st.rerun()


def _text(value, kind: str) -> str:
    if store.is_empty(value):
        return ""
    if kind == "duration":
        return race_tools.clock(value)
    if kind == "int":
        return str(int(value))
    if kind == "number":
        return f"{value:g}"
    return str(value)


flash = st.session_state.pop("mr_races_flash", None)
if flash:
    st.success(flash)

races = store.table(cfg)
today = pd.Timestamp.now().normalize()

# ---- new race ----------------------------------------------------------------------------
with st.expander("Add a race", expanded=races.empty):
    with st.form("mr-race-add", clear_on_submit=True):
        c1, c2, c3 = st.columns([3, 2, 2])
        new_name = c1.text_input("Name")
        new_date = c2.date_input("Date", value=today.date(), format="YYYY-MM-DD")
        new_type = c3.selectbox("Type", ["", *store.TYPES])
        c4, c5, c6, c7 = st.columns(4)
        new_km = c4.text_input("Distance (km)")
        new_climb = c5.text_input("Climb (m)")
        new_place = c6.text_input("Place")
        new_start = c7.text_input("Start (HH:MM)")
        new_web = st.text_input("Web")
        if st.form_submit_button("Add"):
            try:
                race_id = store.add(cfg, {"name": new_name, "date": new_date, "type": new_type,
                                          "distance_km": new_km, "elevation_m": new_climb,
                                          "place": new_place, "start_time": new_start, "web": new_web})
                filled = match.fill(cfg, race_id)
            except store.RaceLogError as exc:
                st.error(str(exc))
            else:
                _done(f"Added {new_name}."
                      + (f" From the watch: {race_tools.changed_text(filled)}." if filled else ""),
                      race_id)

if races.empty:
    st.info("No races yet. Add one above, or import a CSV with `python -m myrun.races import`.")
    common.footer(acts, states)
    st.stop()

# ---- summary -----------------------------------------------------------------------------
run = races[races["status"].isin(["done", "dnf"])]
planned = races[(races["status"] == "planned") & (races["date"] >= today)].sort_values("date")
items = [("Races run", f"{len(run)}"), ("This year", f"{int((run['date'].dt.year == today.year).sum())}")]
items += race_progress.best_cards(progress.bests(races))
st.markdown(cards.summary_html(items), unsafe_allow_html=True)
if len(planned):
    strip = []
    for race in planned.head(3).itertuples():
        days = (race.date - today).days
        when = "today" if days == 0 else "tomorrow" if days == 1 else f"in {days} days"
        strip.append(("Next" if not strip else "Then", f"{race.name.strip()}, {race.date:%a %d %b}, {when}"))
    st.markdown(cards.strip_html(strip), unsafe_allow_html=True)

# ---- log or progress ---------------------------------------------------------------------
VIEWS = ("Log", "Progress")
if "mr-races-view" not in st.session_state:
    st.session_state["mr-races-view"] = (
        "Progress" if st.query_params.get("view") == "progress" else "Log")
view = st.segmented_control("View", VIEWS, key="mr-races-view", label_visibility="collapsed") or "Log"


@st.cache_data(show_spinner=False, max_entries=2)
def _context(_races: pd.DataFrame, _acts: pd.DataFrame, key: tuple):
    return race_progress.build(_races, _acts)


# Built again when a race is added, changed or deleted, or an input file changes.
context = _context(races, acts, (len(races), int(races["id"].sum()), str(races["updated_at"].max()),
                                 common._key(cfg)))
if view == "Progress":
    st.query_params["view"] = "progress"
    race_progress.render(context)
    common.footer(acts, states)
    st.stop()
if "view" in st.query_params:
    del st.query_params["view"]

# ---- the list ----------------------------------------------------------------------------
# Filter keys do not start with "mr_races-": those are dropped when the selection starts over.
FILTERS = {"mr-flt-query": "", "mr-flt-year": "All", "mr-flt-type": [], "mr-flt-distance": [],
           "mr-flt-status": "All"}


def _reset_filters() -> None:
    for name, empty in FILTERS.items():
        st.session_state[name] = list(empty) if isinstance(empty, list) else empty


def _filtered() -> pd.DataFrame:
    chosen = st.session_state
    year = chosen["mr-flt-year"]
    found = race_tools.filtered(cfg, year=None if year == "All" else year,
                                query=chosen["mr-flt-query"])
    return listing.narrow(found, chosen["mr-flt-type"], chosen["mr-flt-distance"],
                          chosen["mr-flt-status"]).reset_index(drop=True)


for name, empty in FILTERS.items():
    st.session_state.setdefault(name, list(empty) if isinstance(empty, list) else empty)
wanted = st.query_params.get("race")
arrived = wanted != st.session_state.get("mr_races_last")      # the URL changed: follow it
if arrived:
    for key in [k for k in st.session_state if str(k).startswith("mr_races-")]:
        del st.session_state[key]
    # a race named in the URL is always shown: filters that hide it are cleared
    if wanted in set(races["id"].astype(str)) - set(_filtered()["id"].astype(str)):
        _reset_filters()

years = sorted(races["date"].dt.year.dropna().astype(int).unique(), reverse=True)
with st.container(horizontal=True, vertical_alignment="bottom"):
    st.text_input("Search", placeholder="name or place", key="mr-flt-query", width=200)
    st.selectbox("Year", ["All", *years], key="mr-flt-year", width=100)
    st.pills("Type", sorted(races["type"].dropna().unique()), selection_mode="multi",
             key="mr-flt-type")
    st.pills("Distance", listing.DISTANCE_GROUPS, selection_mode="multi", key="mr-flt-distance")
    st.segmented_control("Status", listing.STATUS_FILTERS, key="mr-flt-status")
shown = _filtered()
with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(f"{len(shown)} of {len(races)} races", width="content")
    st.button("Reset filters", on_click=_reset_filters, type="tertiary",
              disabled=all(st.session_state[k] == v for k, v in FILTERS.items()))
if shown.empty:
    st.caption("No races match.")
    common.footer(acts, states)
    st.stop()

table = listing.frame(shown, listing.pb_ids(races))
# Without a race in the URL the page opens on the latest race run, not on a planned one.
default = (shown.index[shown["id"].astype(str) == str(wanted)].tolist()
           or shown.index[shown["status"] != "planned"].tolist() or [0])
key = hashlib.sha1(",".join(shown["id"].astype(str)).encode()).hexdigest()[:10]
dark = st.context.theme.type == "dark"


def _number(label: str, **kwargs):
    return st.column_config.NumberColumn(label, **kwargs)      # the Styler formats the values


picked = st.dataframe(
    listing.styled(table, dark), hide_index=True, on_select="rerun", selection_mode="single-row",
    key=f"mr_races-{key}", selection_default={"selection": {"rows": default[:1]}},
    height=min(36 * (len(table) + 1) + 2, 520), placeholder="",
    column_config={
        "date": st.column_config.DatetimeColumn(fmt.label("date"), width=80),
        "name": st.column_config.TextColumn("Race", width=215),
        "type": st.column_config.TextColumn(fmt.label("type"), width=55),
        "distance_km": _number("km", width=50),
        "elevation_m": _number("D+ m", width=55),
        "time_s": _number("Time", width=110),
        "pace_s": _number("min/km", width=60),
        "rank": _number("Rank", width=95),
        "rank_pct": _number("Overall %", width=85,
                            help="Position as a share of all finishers: top x %, lower is better"),
        "rank_gender_pct": _number("Gender %", width=85,
                                   help="Position as a share of the finishers of your gender"),
        "rank_category_pct": _number("Category %", width=90,
                                     help="Position as a share of the age category"),
        "diploma": st.column_config.CheckboxColumn("Diploma", width=65),
    })
st.markdown(cards.legend_html(
    [*((f"top {edge} %", f"band{n}") for n, edge in enumerate(listing.PCT_BANDS, start=1)),
     ("PB", "pb"), *((kind, f"type-{kind}") for kind in listing.TINTED_TYPES)],
    "The % columns give the position as top x % of the finishers: lower is better. "
    "PB: personal best at that distance on that day (road, official time)."),
    unsafe_allow_html=True)
sel = [i for i in (picked.selection.rows if picked is not None else []) if i < len(shown)]
row = shown.iloc[sel[0] if sel else default[0]]
race_id = int(row["id"])
if st.query_params.get("race") != str(race_id):
    st.query_params["race"] = str(race_id)
st.session_state["mr_races_last"] = str(race_id)
st.download_button("The whole log (CSV)", store.export_frame(cfg).to_csv(index=False),
                   file_name="race-log.csv", mime="text/csv")

# ---- one race ----------------------------------------------------------------------------
race = store.get(cfg, race_id)
st.header(str(race["name"]).strip())
facts = [f"{row['date']:%A %d %B %Y}"]
for field in ("start_time", "place", "type"):
    if not store.is_empty(race.get(field)):
        facts.append(str(race[field]))
if not store.is_empty(race.get("bib")):
    facts.append(f"bib {race['bib']}")
if race["status"] != "done":
    facts.append({"planned": "planned", "dnf": "did not finish", "dns": "did not start"}[race["status"]])
st.caption(" · ".join(facts))

official, watch = race.get("official_time_s"), race.get("watch_time_s")
detail = []
if not store.is_empty(official):
    detail.append(("Official time", race_tools.clock(official)))
    if not store.is_empty(race.get("distance_km")):
        detail.append(("Pace", race_tools.pace(official, race["distance_km"])))
if not store.is_empty(race.get("gun_time_s")):
    detail.append(("Gun time", race_tools.clock(race["gun_time_s"])))
if not store.is_empty(watch):
    gap = "" if store.is_empty(official) else f" · {watch - official:+.0f} s"
    detail.append((f"Watch time{gap}", race_tools.clock(watch)))
for label, rank, total, pct in (("Rank", "rank_all", "total_all", "rank_pct"),
                                ("Gender", "rank_gender", "total_gender", "rank_gender_pct"),
                                ("Category", "rank_category", "total_category",
                                 "rank_category_pct")):
    if store.is_empty(race.get(rank)):
        continue
    if rank == "rank_category" and not store.is_empty(race.get("category")):
        label = str(race["category"])
    of = "" if store.is_empty(race.get(total)) else f" / {int(race[total])}"
    under = "" if store.is_empty(row[pct]) else f"top {row[pct]:.1f} %"
    detail.append((label, f"{int(race[rank])}{of}", under, listing.pct_band(row[pct])))
st.markdown(cards.summary_html(detail), unsafe_allow_html=True)
if not store.is_empty(race.get("splits")):
    st.caption(f"Splits: {race['splits']}")
if race["status"] == "done":
    race_progress.render_race(context, race)

course = []
for label, stated, measured, unit in (("Distance", "distance_km", "watch_distance_km", "km"),
                                      ("Climb", "elevation_m", "watch_elevation_m", "m")):
    parts = []
    if not store.is_empty(race.get(stated)):
        parts.append(f"{race[stated]:g} {unit}")
    if not store.is_empty(race.get(measured)):
        parts.append(f"watch {race[measured]:g} {unit}")
    if parts:
        course.append((label, ", ".join(parts)))
if course:
    st.markdown(cards.strip_html(course), unsafe_allow_html=True)

activity_id = race.get("activity_id")
outgoing = [("Garmin", race.get("garmin_url")), ("Strava", race.get("strava_url")),
            ("Race website", race.get("web"))]
if not store.is_empty(activity_id) and (acts["activity_id"] == activity_id).any():
    outgoing.insert(0, ("Route analysis",
                        f"./Analysis?activity={str(activity_id).removeprefix('activity-')}"))
    st.markdown(cards.page_link_html("Activity", "Activity", {"id": str(activity_id)}, outgoing),
                unsafe_allow_html=True)
else:
    st.markdown(cards.links_html(outgoing), unsafe_allow_html=True)
if race["status"] == "planned":
    goals = planner.goals_text(store.plan(cfg, race_id))
    if goals:
        st.markdown(cards.strip_html([(f"Goal {g}", text) for g, text in goals]),
                    unsafe_allow_html=True)
    st.markdown(cards.page_link_html("Race plan" if goals else "Plan this race", "Plan",
                                     {"race": str(race_id)}), unsafe_allow_html=True)
if not store.is_empty(race.get("note")):
    st.markdown(cards.note_html(str(race["note"])), unsafe_allow_html=True)

diploma = store.diploma_path(cfg, race)
if diploma is not None:
    mime = "application/pdf" if diploma.suffix.lower() == ".pdf" else f"image/{diploma.suffix.lower().lstrip('.')}"
    st.download_button(f"Diploma ({diploma.name})", diploma.read_bytes(), file_name=diploma.name,
                       mime=mime, key=f"mr-race-diploma-{race_id}")
    if diploma.suffix.lower() != ".pdf":
        st.image(str(diploma), width=480)
elif not store.is_empty(race.get("diploma")):
    st.caption(f"Diploma file not found in the diplomas folder: {race['diploma']}")

for source, where in (("mail", "mail"), ("web", "the results site")):
    read = [store.FIELDS[f][1].lower() for f in store.FIELDS if race["sources"].get(f) == source]
    if read:
        st.markdown(cards.note_html(f"Read from {where}, worth a check: " + ", ".join(read) + "."),
                    unsafe_allow_html=True)
if race["status"] == "done":
    missing = [store.FIELDS[f][1].lower() for f in race_tools.RESULT_FIELDS if store.is_empty(race.get(f))]
    if missing:
        st.markdown(cards.note_html("Still missing: " + ", ".join(missing) + "."), unsafe_allow_html=True)

# ---- edit --------------------------------------------------------------------------------
with st.expander("Edit"):
    with st.form(f"mr-race-edit-{race_id}"):
        typed = {}
        c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
        typed["name"] = c1.text_input("Name", value=str(race["name"]))
        typed["date"] = c2.date_input("Date", value=row["date"].date(), format="YYYY-MM-DD")
        typed["status"] = c3.selectbox("Status", store.STATUSES, index=store.STATUSES.index(race["status"]))
        options = ["", *store.TYPES]
        typed["type"] = c4.selectbox("Type", options, index=options.index(race["type"])
                                     if race.get("type") in options else 0)
        groups = (("place", "start_time", "distance_km", "elevation_m"),
                  ("official_time_s", "watch_time_s", "watch_distance_km", "watch_elevation_m"),
                  ("gun_time_s", "bib", "splits"),
                  ("rank_all", "total_all", "rank_gender", "total_gender"),
                  ("category", "rank_category", "total_category"),
                  ("web", "garmin_url", "strava_url"))
        for group in groups:
            for column, field in zip(st.columns(len(group)), group):
                kind, label = store.FIELDS[field]
                hint = " (h:mm:ss)" if kind == "duration" else " (HH:MM)" if kind == "clock" else ""
                typed[field] = column.text_input(label + hint, value=_text(race.get(field), kind))
        typed["note"] = st.text_area("Note", value="" if store.is_empty(race.get("note")) else race["note"])
        if st.form_submit_button("Save"):
            try:
                changed = store.update(cfg, race_id, typed)
            except store.RaceLogError as exc:
                st.error(str(exc))
            else:
                _done(f"Saved: {race_tools.changed_text(changed)}." if changed else "Nothing changed.",
                      race_id)

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Fill from the watch", key=f"mr-race-fill-{race_id}",
                     help="Time, distance, climb and links of the run recorded that day. "
                          "Only fills what is empty."):
            filled = match.fill(cfg, race_id)
            _done(f"From the watch: {race_tools.changed_text(filled)}." if filled
                  else "Nothing to fill: no run of that distance on that day, or all there.", race_id)
    with b2:
        upload = st.file_uploader("Diploma (PDF or image)", type=["pdf", "png", "jpg", "jpeg"],
                                  key=f"mr-race-upload-{race_id}")
        if upload is not None and st.button("Save diploma", key=f"mr-race-attach-{race_id}"):
            try:
                name = store.attach_diploma(cfg, race_id, data=upload.getvalue(), filename=upload.name)
            except store.RaceLogError as exc:
                st.error(str(exc))
            else:
                _done(f"Diploma saved as {name}.", race_id)
    sure = st.checkbox("Delete this race", key=f"mr-race-sure-{race_id}")
    if sure and st.button("Delete", key=f"mr-race-delete-{race_id}", type="primary"):
        store.delete(cfg, race_id)
        st.query_params.clear()
        _done(f"Deleted {str(race['name']).strip()}.")

common.footer(acts, states)
