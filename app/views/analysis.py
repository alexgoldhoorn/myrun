"""Analysis: route profiles, sections, trail type and surface, for runs and GPX files."""

import hashlib

import pandas as pd
import streamlit as st

from myrun import links
from myrun.config import RUN_SPORTS
from myrun.routes import charts as route_charts
from myrun.routes import inbox, store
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
st.markdown(cards.summary_html(items), unsafe_allow_html=True)
for note in meta.get("notes") or []:
    st.markdown(cards.note_html(f"Note: {note}"), unsafe_allow_html=True)

if a.points is not None and len(a.points):
    st.plotly_chart(route_charts.profile_figure(a.points, a.sections))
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
    keep = ["type", "from_km", "to_km", "length_km", "d_plus_m", "d_minus_m", "avg_grade_pct",
            "max_up_pct", "max_down_pct", "main_type", "technicality", "technical_descent"]
    keep = [c for c in keep if c in secs]
    names = {"type": "Type", "from_km": "From km", "to_km": "To km", "length_km": "km",
             "d_plus_m": "D+ m", "d_minus_m": "D- m", "avg_grade_pct": "Avg %",
             "max_up_pct": "Max up %", "max_down_pct": "Max down %", "main_type": "Trail type",
             "technicality": "Technicality (0-5)", "technical_descent": "Technical descent"}
    formats = {"from_km": "%.2f", "to_km": "%.2f", "length_km": "%.2f", "d_plus_m": "%.0f",
               "d_minus_m": "%.0f", "avg_grade_pct": "%+.1f", "max_up_pct": "%.0f",
               "max_down_pct": "%.0f", "technicality": "%.1f"}
    st.dataframe(secs[keep], hide_index=True, column_config={
        c: st.column_config.NumberColumn(names[c], format=formats[c]) if c in formats
        else st.column_config.Column(names[c]) for c in keep})

bins = s.get("bins_km") or {}
if bins:
    st.subheader("Distance per gradient")
    labels = [k.split(" ", 1)[1] for k in bins if k.startswith("up ")]
    band = pd.DataFrame({"gradient %": labels,
                         "up km": [bins.get(f"up {b}", 0.0) for b in labels],
                         "down km": [bins.get(f"down {b}", 0.0) for b in labels]})
    st.dataframe(band.round(1), hide_index=True, width="content")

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
