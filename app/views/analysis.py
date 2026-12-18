"""Analysis: route profiles, sections, trail type and surface, for runs and GPX files."""

import hashlib
import html
from datetime import date, datetime, time, timedelta

import pandas as pd
import streamlit as st

from myrun import links
from myrun.config import RUN_SPORTS
from myrun.optional import read_races
from myrun.routes import charts as route_charts
from myrun.routes import conditions, inbox, plan, similar, store, terrain, trailnotes
from myrun.routes import tools as route_tools
from myrun.routes.analyze import run
from myrun.routes.dem import DemError
from myrun.routes.track import TrackError
from myrun.ui import cards, common

cfg = common.setup("Analysis")
acts = common.load_activities(cfg)
states = common.cached("input_states", cfg)
common.banner(states)
st.title("Route analysis")


def _analyze(**source) -> str | None:
    """Run one analysis with a spinner; returns its folder name, or None after an error."""
    with st.spinner("Analyzing: terrain heights, sections, trail type and surface…"):
        try:
            _, folder = run(cfg=cfg, origin="dashboard", **source)
        except DemError as exc:
            st.error(f"Terrain heights could not be downloaded right now ({exc}). "
                     "Try again in a while.")
            return None
        except (TrackError, ValueError, OSError) as exc:
            st.error(f"Could not analyze this route: {exc}")
            return None
    return folder


@st.cache_data(ttl=3600, show_spinner="Sun, shade and weather along the route…")
def _conditions(folder: str, start_iso: str, target_s: float, use_terrain: bool, analyzed: str):
    stored = store.load(folder, cfg)
    factors = None
    if use_terrain:
        factors = terrain.point_factors(stored.points, terrain.load_learned(cfg))["factor"].to_numpy()
    return route_tools.conditions_for(stored, cfg, datetime.fromisoformat(start_iso), target_s, factors)


def _forget_selection() -> None:
    for key in [k for k in st.session_state if str(k).startswith("mr_analyses")]:
        del st.session_state[key]


def _select(folder: str) -> None:
    st.query_params.clear()
    st.query_params["a"] = folder
    _forget_selection()                  # the table selection follows the URL
    st.rerun()


# ---- ?activity=<id>: from the Activity page ------------------------------------------
wanted_activity = st.query_params.get("activity")
if wanted_activity:
    again = st.query_params.get("rerun")
    st.query_params.clear()              # before running: a failure must not retry on reload
    existing = None if again else store.find_activity(wanted_activity, cfg)
    folder = existing or _analyze(activity=wanted_activity)
    if folder:
        _select(folder)

# ---- results of "Analyze now", kept across the rerun that selects the new analysis ----
for kind, text in st.session_state.pop("mr_drop_results", []):
    getattr(st, kind)(text)

# ---- new analysis --------------------------------------------------------------------
saved = store.list_all(cfg)
waiting, ignored = inbox.scan(cfg.route_inbox) if cfg.route_inbox else ([], [])
drop_tab = f"Drop folder ({len(waiting)} waiting)" if waiting else "Drop folder"
with st.expander("New analysis", expanded=saved.empty or bool(waiting)):
    by_activity, by_upload, by_drop = st.tabs(["From an activity", "Upload a GPX", drop_tab])
    with by_activity:
        gps = acts[acts["has_streams"]].sort_values("start", ascending=False) if len(acts) else acts
        runs_first = st.toggle("Runs only", value=True)
        if runs_first and len(gps):
            gps = gps[gps["sport"].isin(RUN_SPORTS)]
        if gps.empty:
            st.caption("No activities with GPS streams.")
        else:
            options = {r.activity_id: f"{r.name} · {r.start:%a %d %b %Y} · {r.distance_km:.1f} km"
                       for r in gps.head(500).itertuples()}
            chosen = st.selectbox("Activity", list(options), format_func=options.get)
            done_before = store.find_activity(chosen, cfg)
            label = "Analyze again" if done_before else "Analyze"
            if st.button(label, key="mr-an-activity", type="primary"):
                folder = _analyze(activity=chosen)
                if folder:
                    _select(folder)
            if done_before:
                st.caption("Already analyzed: pick it in the list below, or analyze again.")
    with by_upload:
        upload = st.file_uploader("GPX file (a recorded run or a planned route)", type=["gpx"])
        if upload is not None and st.button("Analyze", key="mr-an-upload", type="primary"):
            path = store.keep_upload(upload.name, upload.getvalue(), cfg)
            folder = _analyze(gpx=path)
            path.unlink(missing_ok=True)     # the analysis keeps its own copy (source.gpx)
            if folder:
                _select(folder)
    with by_drop:
        if cfg.route_inbox is None:
            st.caption("No drop folder configured (routes.inbox_dir in the config).")
        else:
            where = cfg.route_inbox_label or str(cfg.route_inbox)
            st.caption(f"Drop GPX files in {where}. A scheduled job analyzes them; "
                       "they then move to done/ (or failed/, with the reason).")
            if waiting:
                st.write("Waiting: " + ", ".join(p.name for p in waiting))
                if st.button("Analyze now", key="mr-an-drop", type="primary"):
                    with st.spinner(f"Analyzing {len(waiting)} file(s)…"):
                        results, _ = inbox.process(cfg.route_inbox, cfg, origin="dashboard",
                                                   settle_s=10)
                    st.session_state["mr_drop_results"] = [
                        ("success", f"{r.file}: {r.distance_km} km, D+ {r.d_plus_m} m") if r.ok
                        else ("warning", f"{r.file}: {r.error}") if r.retry
                        else ("error", f"{r.file}: {r.error} (moved to {r.moved_to})")
                        for r in results] or [("info", "Nothing to analyze (already taken, or "
                                                       "still uploading).")]
                    good = [r.folder for r in results if r.ok]
                    if good:
                        st.session_state["mr_after_drop"] = good[-1]
                    else:
                        st.rerun()
            else:
                st.caption("Nothing waiting.")
            if ignored:
                st.caption("Not GPX, left alone: " + ", ".join(ignored))
if st.session_state.get("mr_after_drop"):
    _select(st.session_state.pop("mr_after_drop"))

if saved.empty:
    st.info("No analyses yet. Pick an activity or upload a GPX file above.")
    common.footer(acts, states)
    st.stop()

# ---- saved analyses ------------------------------------------------------------------
st.header("Analyses")
table = saved.copy()
table["kind"] = ["activity" if pd.notna(a) and a else "GPX" for a in table["activity_id"]]
starts = {} if acts.empty else dict(zip(acts["activity_id"].astype(str).str.removeprefix("activity-"),
                                         acts["start"]))
table["run_date"] = [f"{starts[str(a)]:%Y-%m-%d}" if pd.notna(a) and str(a) in starts else ""
                     for a in table["activity_id"]]
for col in ("distance_km", "d_plus_m", "d_minus_m", "max_ele_m", "technical_km"):
    table[col] = pd.to_numeric(table[col], errors="coerce")
table["created"] = pd.to_datetime(table["created"]).dt.strftime("%Y-%m-%d %H:%M")
shown_cols = ["name", "run_date", "distance_km", "d_plus_m", "d_minus_m", "max_ele_m", "technical_km",
              "kind", "created"]
wanted = st.query_params.get("a")
if wanted != st.session_state.get("mr_last_a"):    # the URL changed (back, forward, a link)
    _forget_selection()
rows = table.index[table["folder"] == wanted].tolist() or [0]
# A selection is a row number: the key changes with the list, so a row added or removed by
# the drop-folder job or the command line never shifts the selection onto another route.
listing = hashlib.sha1("\n".join(table["folder"]).encode()).hexdigest()[:10]
picked = st.dataframe(
    table[shown_cols], hide_index=True, on_select="rerun", selection_mode="single-row",
    key=f"mr_analyses-{listing}", selection_default={"selection": {"rows": rows[:1]}},
    height=min(36 * (len(table) + 1) + 2, 320),
    column_config={
        "name": st.column_config.TextColumn("Route"),
        "run_date": st.column_config.TextColumn("Run on"),
        "distance_km": st.column_config.NumberColumn("km", format="%.1f"),
        "d_plus_m": st.column_config.NumberColumn("D+ m", format="%.0f"),
        "d_minus_m": st.column_config.NumberColumn("D- m", format="%.0f"),
        "max_ele_m": st.column_config.NumberColumn("Highest m", format="%.0f"),
        "technical_km": st.column_config.NumberColumn("Technical km", format="%.1f"),
        "kind": st.column_config.TextColumn("Source"),
        "created": st.column_config.TextColumn("Analyzed"),
    })
sel = [i for i in (picked.selection.rows if picked is not None else []) if i < len(table)]
row = table.iloc[sel[0] if sel else rows[0]]
if st.query_params.get("a") != row["folder"]:
    st.query_params["a"] = row["folder"]
st.session_state["mr_last_a"] = row["folder"]

# ---- one analysis --------------------------------------------------------------------
try:
    a = store.load(row["folder"], cfg)
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.stop()
meta, s = a.meta, a.meta.get("summary") or {}
st.header(a.name)
origin = {"dashboard": "from the dashboard", "inbox": "from the drop folder", "cli": "from the "
          "command line", "mcp": "from chat"}.get(meta.get("origin", ""), "")
when = meta.get("created", "")[:16].replace("T", " ")
source_text = (f"activity {meta['activity_id']}" if meta.get("activity_id")
               else meta.get("gpx_name") or meta.get("source", ""))
st.caption(" · ".join(x for x in (source_text, f"analyzed {when}" if when else "", origin,
                                  f"heights: {meta['dem']}" if meta.get('dem') else "") if x))

if meta.get("activity_id"):
    aid = f"activity-{meta['activity_id']}"
    st.markdown(cards.page_link_html("Open the activity", "Activity", {"id": aid},
                                     [("Strava", links.strava_url(aid))]), unsafe_allow_html=True)


def _pace(min_km) -> str:
    if min_km is None or not pd.notna(min_km) or min_km <= 0:
        return ""
    m, sec = int(min_km), int(round((min_km - int(min_km)) * 60))
    m, sec = (m + 1, 0) if sec == 60 else (m, sec)
    return f"{m}:{sec:02d}"


def _v(key, pattern, scale=1.0):
    value = s.get(key)
    return "n/a" if value is None else pattern.format(value * scale)


surface = s.get("surface") or {}
type_km = surface.get("type_km") or {}
items = [("Distance", _v("distance_km", "{:.2f} km")), ("D+", _v("d_plus_m", "{:.0f} m")),
         ("D-", _v("d_minus_m", "{:.0f} m")), ("Highest", _v("max_ele_m", "{:.0f} m")),
         ("D+ per km", _v("d_plus_per_km", "{:.0f} m")), ("Climbs", _v("climbs", "{:.0f}")),
         ("Steepest 100 m", f"{_v('max_up_pct', '{:+.0f}')} / {_v('max_down_pct', '{:+.0f}')} %")]
if surface:
    narrow = sum(type_km.get(t, 0.0) for t in ("singletrack", "technical singletrack", "steps"))
    items += [("Singletrack", f"{narrow:.1f} km"),
              ("Surface known", f"{surface.get('surface_coverage', 0):.0%}")]
effort = s.get("effort") or {}
if effort:
    items += [("Moving time", plan.clock(effort["moving_s"])),
              ("Pace", f"{_pace(effort['pace_min_km'])} /km" if effort.get("pace_min_km") else "n/a"),
              ("Avg HR", f"{effort['avg_hr']:.0f} bpm" if effort.get("avg_hr") else "n/a")]
st.markdown(cards.summary_html(items), unsafe_allow_html=True)
for note in meta.get("notes") or []:
    st.markdown(cards.note_html(f"Note: {note}"), unsafe_allow_html=True)

know = route_tools.trail_knowledge(a.points, a.sections, cfg)
spans = [{"from_km": x["from_km"], "to_km": x["to_km"], "kind": "slow",
          "label": f"{x['slower_pct']:+.0f} %"} for x in know["stretches"]]
spans += [{"from_km": h["from_km"], "to_km": h["to_km"], "kind": "note",
           "label": h["note"]["text"]} for h in know["notes"]]

if a.points is not None and len(a.points):
    plan_key = f"mr-plan-marks-{a.folder.name}"
    shown_marks = plan.parse_marks(st.session_state.get(plan_key, plan.format_marks(
        s.get("waypoints") or [])), s.get("distance_km") or 0)
    st.plotly_chart(route_charts.profile_figure(a.points, a.sections, shown_marks, spans))
    if spans:
        st.caption("Shaded: red where your past runs were slower than the gradient explains, "
                   "blue your own trail notes.")
    colour_by = st.radio("Colour the map by", ["trail type", "gradient"], horizontal=True,
                         disabled="trail_type" not in a.points, key="mr-map-colour")
    by = "grade" if colour_by == "gradient" or "trail_type" not in a.points else "trail_type"
    st.plotly_chart(route_charts.map_figure(a.points, by), config={"scrollZoom": True})
elif "profile" in a.files:
    st.image(str(a.files["profile"]))
    st.caption("Analyzed before the interactive view existed: analyze it again for the map.")

if len(a.sections):
    st.subheader("Sections")
    secs = a.sections.copy()
    if "moving_s" in secs:
        secs["time"] = secs["moving_s"].map(
            lambda v: f"{int(v) // 60}:{int(v) % 60:02d}" if pd.notna(v) else "")
        secs["pace"] = secs["pace_min_km"].map(_pace)
        # text, so a section without a value shows blank instead of "None"
        secs["vam_m_h"] = secs["vam_m_h"].map(lambda v: f"{v:.0f}" if pd.notna(v) else "")
        secs["avg_hr"] = secs["avg_hr"].map(lambda v: f"{v:.0f}" if pd.notna(v) else "")
    if know["sections"] is not None:
        secs["vs_grade"] = know["sections"]["slower_pct"].map(
            lambda v: f"{v:+.0f} %" if pd.notna(v) else "")
    keep = ["type", "from_km", "to_km", "length_km", "d_plus_m", "d_minus_m", "avg_grade_pct",
            "max_up_pct", "max_down_pct", "main_type", "technicality", "technical_descent",
            "vs_grade", "time", "pace", "vam_m_h", "avg_hr"]
    keep = [c for c in keep if c in secs]
    names = {"type": "Type", "from_km": "From km", "to_km": "To km", "length_km": "km",
             "d_plus_m": "D+ m", "d_minus_m": "D- m", "avg_grade_pct": "Avg %",
             "max_up_pct": "Max up %", "max_down_pct": "Max down %", "main_type": "Trail type",
             "technicality": "Technicality (0-5)", "technical_descent": "Technical descent",
             "vs_grade": "Your runs vs grade", "time": "Time (m:ss)", "pace": "Pace /km", "vam_m_h": "Climb m/h", "avg_hr": "HR"}
    formats = {"from_km": "%.2f", "to_km": "%.2f", "length_km": "%.2f", "d_plus_m": "%.0f",
               "d_minus_m": "%.0f", "avg_grade_pct": "%+.1f", "max_up_pct": "%.0f",
               "max_down_pct": "%.0f", "technicality": "%.1f"}
    st.dataframe(secs[keep], hide_index=True, column_config={
        c: st.column_config.NumberColumn(names[c], format=formats[c]) if c in formats
        else st.column_config.Column(names[c]) for c in keep})

# ---- what your runs and notes know of this trail -----------------------------------------
if a.points is not None and len(a.points):
    st.subheader("What you know of this trail")
    learned = terrain.load_learned(cfg)
    if learned is None:
        st.caption("Not learned from your runs yet: `python -m myrun.routes learn` (a daily job "
                   "keeps it up to date).")
    else:
        k_items = [("Covered by your runs", f"{know['coverage']:.0%}"),
                   ("Slow stretches", str(len(know["stretches"]))),
                   ("Your notes on it", str(len(know["notes"])))]
        st.markdown(cards.summary_html(k_items), unsafe_allow_html=True)
        st.caption(f"Where you ran before (places with at least {terrain.MIN_RUNS} runs), how much "
                   "slower you were than your own pace for that gradient, compared with the "
                   "running around it. Roots, stones, sand, holes, overgrowth, a crowd: the runs "
                   "show that it is slow, your notes say why.")
        if know["stretches"]:
            st.dataframe(pd.DataFrame(know["stretches"]), hide_index=True, width="content",
                         column_config={
                             "from_km": st.column_config.NumberColumn("From km", format="%.1f"),
                             "to_km": st.column_config.NumberColumn("To km", format="%.1f"),
                             "slower_pct": st.column_config.NumberColumn("Slower than grade",
                                                                         format="%+.0f %%"),
                             "runs": st.column_config.NumberColumn("Runs")})
    for h in know["notes"]:
        n = h["note"]
        left, right = st.columns([6, 1])
        tags = f" · {', '.join(n['tags'])}" if n.get("tags") else ""
        left.markdown(f"**km {h['from_km']:.1f}-{h['to_km']:.1f}**: {html.escape(n['text'])}  \n"
                      f"<small>{n.get('created', '')[:10]} · written on "
                      f"{html.escape(str(n.get('route', '')))} km "
                      f"{n.get('from_km', 0):g}-{n.get('to_km', 0):g}{tags}</small>",
                      unsafe_allow_html=True)
        if right.button("Delete", key=f"mr-note-del-{n['id']}-{h['from_km']}"):
            trailnotes.delete(cfg, n["id"])
            st.rerun()
    with st.form(f"mr-note-form-{a.folder.name}", clear_on_submit=True):
        st.caption("Add a note on a stretch: it shows on every route that passes there.")
        c1, c2, c3 = st.columns([1, 1, 4])
        total_km = float(a.points["dist_m"].iat[-1]) / 1000.0
        n_from = c1.number_input("From km", 0.0, total_km, 0.0, 0.1, key="mr-note-from")
        n_to = c2.number_input("To km", 0.0, total_km, min(total_km, 1.0), 0.1, key="mr-note-to")
        n_text = c3.text_input("Note", placeholder="loose rocks, narrow, overgrown in summer",
                               key="mr-note-text")
        if st.form_submit_button("Save note"):
            try:
                trailnotes.add(cfg, a.folder.name, n_from, n_to, n_text)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

bins = s.get("bins_km") or {}
if bins:
    st.subheader("Distance per gradient")
    labels = [k.split(" ", 1)[1] for k in bins if k.startswith("up ")]
    band = pd.DataFrame({"gradient %": labels,
                         "up km": [bins.get(f"up {b}", 0.0) for b in labels],
                         "down km": [bins.get(f"down {b}", 0.0) for b in labels]})
    st.dataframe(band.round(1), hide_index=True, width="content")

# ---- runs and races like this one ---------------------------------------------------------
route_km, route_dplus = s.get("distance_km"), s.get("d_plus_m")
estimate = None
if route_km and route_dplus is not None:
    st.subheader("Your runs and races most like this route")
    races, _ = read_races(cfg)
    run_day = None
    if meta.get("activity_id") and not acts.empty:
        hit = acts[acts["activity_id"].astype(str).str.removeprefix("activity-") == str(meta["activity_id"])]
        run_day = hit["start"].iloc[0] if len(hit) else None
    like_races = similar.races_like(races, route_km, route_dplus, skip_day=run_day)
    like_runs = similar.runs_like(acts, route_km, route_dplus, exclude_id=meta.get("activity_id"))
    by_race = similar.estimate(like_races, route_km, route_dplus)
    by_run = similar.estimate(like_runs, route_km, route_dplus)
    estimate = by_race or by_run
    est_items = []
    if by_race:
        est_items.append(("At race effort", f"{plan.clock(by_race[0])}-{plan.clock(by_race[2])}"))
    if by_run:
        est_items.append(("At training effort", f"{plan.clock(by_run[0])}-{plan.clock(by_run[2])}"))
    if est_items:
        st.markdown(cards.summary_html(est_items), unsafe_allow_html=True)
        st.caption("An estimate from your own history, not a prediction: the pace per km-effort "
                   "(km + D+/100) of the closest races and runs below (25th-75th percentile), "
                   "applied to this route. Distance, climbing per km and age decide which are close.")

    def _like_table(df: pd.DataFrame, title: str) -> None:
        if df is None or df.empty:
            return
        t = pd.DataFrame({"name": df["name"], "date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
                          "km": df["km"], "dplus": df["dplus"],
                          "time": df["seconds"].map(plan.clock),
                          "per_km_effort": (df["s_per_km_effort"] / 60).map(_pace)})
        st.caption(title)
        st.dataframe(t, hide_index=True, column_config={
            "name": "Name", "date": "Date", "km": st.column_config.NumberColumn("km", format="%.1f"),
            "dplus": st.column_config.NumberColumn("D+ m", format="%.0f"), "time": "Time",
            "per_km_effort": "Per km-effort"})

    left, right = st.columns(2)
    with left:
        _like_table(like_races, "Races (race log, official time)")
    with right:
        _like_table(like_runs, "Trail runs (moving time)")
    if like_races.empty and like_runs.empty:
        st.caption("No races or trail runs to compare with yet.")

# ---- race plan ---------------------------------------------------------------------------
if a.points is not None and len(a.points) and route_km:
    st.subheader("Race plan")
    left, right = st.columns([2, 1])
    default_marks = plan.format_marks(s.get("waypoints") or [])
    marks_text = left.text_area(
        "Aid stations or other marks, one per line: km and name", value=default_marks,
        key=f"mr-plan-marks-{a.folder.name}", height=120,
        help="Taken from the GPX's waypoints when it has them. Example: 12.5 Aid 1")
    default_target = plan.clock(effort["moving_s"]) if effort else (
        plan.clock(estimate[1]) if estimate else "")
    target_text = right.text_input("Target finish time (h:mm)", value=default_target,
                                   key=f"mr-plan-target-{a.folder.name}")
    target = plan.parse_duration(target_text)
    if target_text and target is None:
        right.caption("Write the time as h:mm, e.g. 3:15.")
    began = route_tools._activity_start(meta, acts)
    if began is None:
        nxt = date.today() + timedelta(days=(6 - date.today().weekday()) or 7)   # next Sunday
        began = datetime.combine(nxt, time(9, 0))
    d1, d2, d3 = st.columns([1, 1, 2])
    race_day = d1.date_input("Race day", value=began.date(), key=f"mr-plan-day-{a.folder.name}")
    start_at = d2.time_input("Start", value=began.time().replace(second=0, microsecond=0),
                             key=f"mr-plan-start-{a.folder.name}", step=300)
    with_weather = d3.toggle("Sun, shade and weather", value=True, key="mr-plan-weather",
                             help="Trees from ESA WorldCover, the sun and the terrain's shadow at "
                                  "the time you pass, the weather from Open-Meteo.")
    marks = plan.parse_marks(marks_text, route_km)
    factors = know["factors"]["factor"].to_numpy() if know["factors"] is not None else None
    use_terrain = factors is not None and bool(pd.notna(factors).any())
    legs = plan.legs(a.points, marks, target, factors if use_terrain else None)
    if with_weather and target:
        cond, cinfo = _conditions(a.folder.name, datetime.combine(race_day, start_at).isoformat(),
                                  float(target), use_terrain, meta.get("created", ""))
        if [n for n in cinfo["notes"] if "unavailable" in n]:
            _conditions.clear()          # a network failure must not stick for the hour
        lc = conditions.leg_conditions(a.points, cond, legs)
        cs = conditions.summary(cond)
        legs["sun"] = lc["sun_pct"].map(lambda v: f"{v:.0f} %")
        legs["temp"] = [f"{x:.0f}-{y:.0f} °C" if pd.notna(x) else "" for x, y in
                        zip(lc["temp_min"], lc["temp_max"])]
        legs["feels"] = lc["feels_max"].map(lambda v: f"{v:.0f} °C" if pd.notna(v) else "")
        legs["wind"] = [f"{w:.0f} ({g:.0f}) km/h" if pd.notna(w) else "" for w, g in
                        zip(lc["wind_max"], lc["gusts_max"])]
        legs["rain"] = [f"{c:.0f} %" if pd.notna(c) else (f"{mm:.1f} mm/h" if pd.notna(mm) else "")
                        for c, mm in zip(lc["rain_pct"], lc["rain_mm_h"])]
        legs["flag"] = lc["flag"]

        def _w(part, key, unit):
            v = cs[part][key]
            return "n/a" if v is None else f"{v:.0f}{unit}"
        items = [("Under trees", f"{cs['trees_pct']:.0f} %" if cs["trees_pct"] is not None else "n/a"),
                 ("In sun (clear sky)", f"{cs['sun_pct']:.0f} %"),
                 (f"Start {cs['start']['time']}", f"{_w('start', 'temp_c', ' °C')} · feels {_w('start', 'feels_c', '')}"),
                 (f"Finish {cs['finish']['time']}", f"{_w('finish', 'temp_c', ' °C')} · feels {_w('finish', 'feels_c', '')}"),
                 ("Wind at start", _w("start", "wind_kmh", " km/h")),
                 ("Cloud at start", _w("start", "cloud_pct", " %"))]
        if cs["dark_pct"] >= 1:
            items.append(("In the dark", f"{cs['dark_pct']:.0f} %"))
        st.markdown(cards.summary_html(items), unsafe_allow_html=True)
        land = ", ".join(f"{k} {v:.0f} %" for k, v in sorted(cs["land"].items(), key=lambda kv: -kv[1]))
        st.caption((f"Weather: {cinfo['weather_source']}. " if cinfo.get("weather_source") else "")
                   + (f"Land: {land}. " if land else "")
                   + "In sun = sun up, no ridge in the way and no trees overhead, for a clear sky "
                     "(the cloud cover is beside it). The temperature is set between the lowest and "
                     "highest point by height. " + conditions.WORLDCOVER_ATTRIBUTION + "; "
                   + conditions.WEATHER_ATTRIBUTION + ".")
        for n in cinfo["notes"]:
            st.caption(f"Note: {n}")
    if "terrain_pct" in legs:
        legs["terrain"] = legs["terrain_pct"].map(lambda v: f"{v:+.0f} %" if abs(v) >= 3 else "")
    shown = ["from", "to", "at_km", "km", "d_plus_m", "d_minus_m", "trail", "terrain",
             "leg_time", "at_time", "sun", "temp", "feels", "wind", "rain", "flag"]
    shown = [c for c in shown if c in legs]
    st.dataframe(legs[shown], hide_index=True, column_config={
        "from": "From", "to": "To", "at_km": st.column_config.NumberColumn("At km", format="%.1f"),
        "km": st.column_config.NumberColumn("km", format="%.1f"),
        "d_plus_m": st.column_config.NumberColumn("D+ m", format="%.0f"),
        "d_minus_m": st.column_config.NumberColumn("D- m", format="%.0f"),
        "trail": "Trail type", "terrain": "Terrain (your runs)", "leg_time": "Leg time", "at_time": "Time at arrival",
        "sun": "In sun", "temp": "Temperature", "feels": "Feels up to", "wind": "Wind (gusts)",
        "rain": "Rain (chance or mm/h)", "flag": "Watch out"})
    st.caption("The target time is shared out by km-effort (km + D+/100): a leg with a big climb "
               "gets more time than a flat one of the same length"
               + (", and a leg where your runs were slower than the gradient explains gets more "
                  "again (Terrain)." if use_terrain else ".") + (" Default: this run's moving time." if effort else
                                " Default: the middle of the estimate above." if estimate else ""))
    st.download_button("Race plan (CSV)", legs[shown].round(2).to_csv(index=False),
                       file_name=f"{a.folder.name}-plan.csv", mime="text/csv", key="mr-dl-plan")

st.subheader("Files")
cols = st.columns(4)
for col, (key, label, mime) in zip(cols, (("gpx", "GPX with terrain heights", "application/gpx+xml"),
                                          ("sections", "Sections (CSV)", "text/csv"),
                                          ("profile", "Profile (PNG)", "image/png"))):
    if key in a.files:
        col.download_button(label, a.files[key].read_bytes(), file_name=f"{a.folder.name}-{a.files[key].name}",
                            mime=mime, key=f"mr-dl-{key}")
if meta.get("report"):
    cols[3].download_button("Text report", meta["report"], file_name=f"{a.folder.name}.txt",
                            mime="text/plain", key="mr-dl-report")
    with st.expander("Text report"):
        st.code(meta["report"], language=None)

with st.expander("Manage"):
    left, right = st.columns(2)
    again = store.rerun_source(a)
    if left.button("Analyze again", disabled=again is None, key="mr-rerun",
                   help="With the current map data and rules" if again else
                   "The input file was not kept (analyzed before copies were kept)"):
        folder = _analyze(**again)
        if folder:
            _select(folder)
    # keyed per analysis: a tick on one route never arms Delete on another
    sure = right.checkbox(f"Yes, delete \"{a.name}\"", key=f"mr-del-sure-{a.folder.name}")
    if right.button("Delete", disabled=not sure, key=f"mr-del-{a.folder.name}"):
        store.delete(a.folder.name, cfg)
        st.session_state.pop(f"mr-del-sure-{a.folder.name}", None)
        st.query_params.clear()
        _forget_selection()
        st.rerun()

if meta.get("attribution"):
    st.caption(meta["attribution"])
common.footer(acts, states)
