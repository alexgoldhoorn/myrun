"""Races: the race log. Every race run or planned, with results, links and diplomas."""

import hashlib

import pandas as pd
import streamlit as st

from myrun import fmt
from myrun.races import match, store
from myrun.races import tools as race_tools
from myrun.ui import cards, common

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
road = run[(run["type"] == "road") & run["official_time_s"].notna()]
for label, km, tolerance in race_tools.BEST_DISTANCES:
    near = road[(road["distance_km"] - km).abs() <= tolerance]
    if len(near):
        best = near.loc[near["official_time_s"].idxmin()]
        items.append((f"Best {label}", f"{race_tools.clock(best['official_time_s'])} · {best['date']:%Y}"))
st.markdown(cards.summary_html(items), unsafe_allow_html=True)
if len(planned):
    strip = []
    for race in planned.head(3).itertuples():
        days = (race.date - today).days
        when = "today" if days == 0 else "tomorrow" if days == 1 else f"in {days} days"
        strip.append(("Next" if not strip else "Then", f"{race.name.strip()}, {race.date:%a %d %b}, {when}"))
    st.markdown(cards.strip_html(strip), unsafe_allow_html=True)

# ---- the list ----------------------------------------------------------------------------
f1, f2, f3 = st.columns([3, 2, 2])
query = f1.text_input("Search", placeholder="name or place")
years = sorted(races["date"].dt.year.dropna().astype(int).unique(), reverse=True)
year = f2.selectbox("Year", ["All", *years])
kinds = f3.multiselect("Type", sorted(races["type"].dropna().unique()))
shown = race_tools.filtered(cfg, year=None if year == "All" else year, query=query)
if kinds:
    shown = shown[shown["type"].isin(kinds)]
shown = shown.reset_index(drop=True)
if shown.empty:
    st.caption("No races match.")
    common.footer(acts, states)
    st.stop()

listing = pd.DataFrame({
    "date": shown["date"],
    "name": shown["name"].str.strip(),
    "place": shown["place"].fillna(""),
    "type": shown["type"].fillna(""),
    "distance_km": shown["distance_km"],
    "elevation_m": shown["elevation_m"],
    "time": [race_tools.clock(o) if not store.is_empty(o) else
             (f"{race_tools.clock(w)} (watch)" if not store.is_empty(w) else "")
             for o, w in zip(shown["official_time_s"], shown["watch_time_s"])],
    "pace": [race_tools.pace(o, km).removesuffix("/km") if not store.is_empty(o) else ""
             for o, km in zip(shown["official_time_s"], shown["distance_km"])],
    "rank": [race_tools._rank(r, t, p).split(" (")[0] for r, t, p in
             zip(shown["rank_all"], shown["total_all"], shown["rank_pct"])],
    "rank_pct": shown["rank_pct"],
    "status": shown["status"].where(shown["status"] != "done", ""),
    "diploma": shown["diploma"].notna() & (shown["diploma"] != ""),
})
wanted = st.query_params.get("race")
if wanted != st.session_state.get("mr_races_last"):       # the URL changed: follow it
    for key in [k for k in st.session_state if str(k).startswith("mr_races-")]:
        del st.session_state[key]
# Without a race in the URL the page opens on the latest race run, not on a planned one.
default = (shown.index[shown["id"].astype(str) == str(wanted)].tolist()
           or shown.index[shown["status"] != "planned"].tolist() or [0])
key = hashlib.sha1(",".join(shown["id"].astype(str)).encode()).hexdigest()[:10]
picked = st.dataframe(
    listing, hide_index=True, on_select="rerun", selection_mode="single-row",
    key=f"mr_races-{key}", selection_default={"selection": {"rows": default[:1]}},
    height=min(36 * (len(listing) + 1) + 2, 420),
    column_config={
        "date": st.column_config.DateColumn(fmt.label("date"), format="DD MMM YYYY"),
        "name": st.column_config.TextColumn("Race"),
        "place": st.column_config.TextColumn(fmt.label("place")),
        "type": st.column_config.TextColumn(fmt.label("type")),
        "distance_km": st.column_config.NumberColumn("km", format="%.1f"),
        "elevation_m": st.column_config.NumberColumn("D+ m", format="%.0f"),
        "time": st.column_config.TextColumn("Time"),
        "pace": st.column_config.TextColumn("min/km"),
        "rank": st.column_config.TextColumn("Rank"),
        "rank_pct": st.column_config.NumberColumn("Rank %", format="%.1f"),
        "status": st.column_config.TextColumn("Status"),
        "diploma": st.column_config.CheckboxColumn("Diploma"),
    })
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
    if not store.is_empty(row[pct]):
        label += f" · top {row[pct]:.1f} %"
    of = "" if store.is_empty(race.get(total)) else f" / {int(race[total])}"
    detail.append((label, f"{int(race[rank])}{of}"))
st.markdown(cards.summary_html(detail), unsafe_allow_html=True)
if not store.is_empty(race.get("splits")):
    st.caption(f"Splits: {race['splits']}")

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
