"""Command line: `python -m myrun.routes analyze|validate`.

analyze   --gpx FILE | --activity ID  [--step 10] [--dem copernicus|none] [--out DIR] [--no-plot]
          [--no-surface]
osm-tags  --pbf FILE   OSM way tags for trail type and surface (once per OSM refresh)
inbox     [--dir DIR] [--json] [--no-surface] [--settle SECONDS]
          analyzes every GPX in the drop folder (default routes.inbox_dir), moving each to
          done/ or failed/; --json prints one JSON object (for a scheduled job)
list      [--query TEXT]          saved analyses, one line each
show      REF [--marks "12.5 Aid 1;20 Aid 2"] [--target 3:15] [--start "2027-03-14 09:00"]
          one analysis (id, activity id or part of the name): report, runs and races most like
          it with a time range, race plan
races     [--analyze N] [--budget SECONDS] [--type trail|road]
          every race in the race log with its analysis; analyzes up to N missing ones
learn     [--limit N] [--budget SECONDS] [--retry]
          learns where you run slower than the gradient explains, from every run with GPS
          not seen yet (newest first), then relearns the whole table
notes     [REF]                   your trail notes, all or those on one route
note-add  REF FROM_KM TO_KM TEXT  a note on a stretch of a saved analysis
note-delete ID
validate  [--min-dplus 150] [--dem copernicus|none] [--limit N]
          compares the analyzer's D+ with the official D+ of past races in the race log
          (each race matched to the longest run recorded that day).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

from myrun.config import load_config
from myrun.optional import read_races
from myrun.routes import inbox, osm
from myrun.routes.dem import DemError
from myrun.routes.analyze import analyze, report, run, save
from myrun.routes.track import DEFAULT_STEP_M, TrackError, from_activity, from_gpx
from myrun.stravadb import open_db

# Spec, phase 1 acceptance: D+ within 10 % of the official value.
ACCEPT_DPLUS = 0.10


def _race_activity(conn, day: pd.Timestamp) -> str | None:
    from myrun.routes.tools import race_activity
    return race_activity(conn, day)


def validate(args, cfg) -> int:
    races, state = read_races(cfg)
    if races is None:
        print(f"race log not available: {state.message or state.status}")
        return 1
    if "elevation_m" not in races:
        print("race log has no elevation column mapped (race_log_columns.elevation_m)")
        return 1
    races = races[pd.to_numeric(races["elevation_m"], errors="coerce") >= args.min_dplus]
    races = races.drop_duplicates(subset=["date", "elevation_m"])   # the log repeats some rows
    rows = []
    with closing(open_db(cfg)) as conn:
        for _, race in races.sort_values("date", ascending=False).iterrows():
            activity = _race_activity(conn, race["date"])
            if activity is None:
                continue
            try:
                a = analyze(from_activity(activity, cfg=cfg), step_m=args.step, dem=args.dem,
                            surface=False, cfg=cfg)
            except (TrackError, ValueError) as exc:
                print(f"skip {race['name']}: {exc}", file=sys.stderr)
                continue
            official = float(race["elevation_m"])
            s = a.summary
            rows.append({
                "date": f"{race['date']:%Y-%m-%d}", "race": str(race["name"]).strip()[:28],
                "km": round(s["distance_km"], 1), "official": official,
                "analyzer": round(s["d_plus_m"]), "err": (s["d_plus_m"] - official) / official,
                "recorded": round(s["d_plus_recorded_m"]),
                "rec_err": (s["d_plus_recorded_m"] - official) / official,
                "climbs": s["climbs"], "heights": a.dem_name,
            })
            if args.limit and len(rows) >= args.limit:
                break
    if not rows:
        print("no race in the log matched a recorded run with GPS")
        return 1
    table = pd.DataFrame(rows)
    ok = table["err"].abs() <= ACCEPT_DPLUS
    out = table.assign(err=table["err"].map("{:+.0%}".format),
                       rec_err=table["rec_err"].map("{:+.0%}".format))
    print(out.to_string(index=False))
    print(f"\n{ok.sum()} of {len(table)} races within {ACCEPT_DPLUS:.0%} of the official D+ "
          f"(median |error| {table['err'].abs().median():.1%}; recorded heights "
          f"{table['rec_err'].abs().median():.1%}).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m myrun.routes", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    an = sub.add_parser("analyze", help="analyze one route")
    src = an.add_mutually_exclusive_group(required=True)
    src.add_argument("--gpx", help="path to a GPX file")
    src.add_argument("--activity", help="Strava activity id (from the local mirror)")
    an.add_argument("--out", help="output folder (default <cache_dir>/routes/<name>)")
    an.add_argument("--no-plot", action="store_true")
    an.add_argument("--no-surface", action="store_true", help="skip OSM trail type and surface")
    an.add_argument("--origin", default="cli", help=argparse.SUPPRESS)
    ib = sub.add_parser("inbox", help="analyze every GPX in the drop folder")
    ib.add_argument("--dir", help="drop folder (default routes.inbox_dir in the config)")
    ib.add_argument("--json", action="store_true", help="print one JSON object")
    ib.add_argument("--no-surface", action="store_true")
    ib.add_argument("--settle", type=float, default=0.0,
                    help="skip files modified less than this many seconds ago (still uploading)")
    ib.add_argument("--config", help="myrun config file")
    ot = sub.add_parser("osm-tags", help="extract OSM way tags from a .pbf (once per OSM refresh)")
    ot.add_argument("--pbf", required=True, help="OSM extract, e.g. cataluna-latest.osm.pbf")
    ot.add_argument("--config", help="myrun config file")
    ls = sub.add_parser("list", help="saved analyses")
    ls.add_argument("--query", default="")
    sh = sub.add_parser("show", help="one saved analysis, with similar runs and a race plan")
    sh.add_argument("ref", help="analysis id, activity id or part of the route name")
    sh.add_argument("--marks", default="", help="'km name' marks, separated by ; or new lines")
    sh.add_argument("--target", default="", help="target finish time h:mm")
    sh.add_argument("--start", default="",
                    help="race day and start, 'YYYY-MM-DD HH:MM' (or today/tomorrow): sun, "
                         "shade and weather along the route")
    rc = sub.add_parser("races", help="every race of the race log with its analysis")
    rc.add_argument("--analyze", type=int, default=3, help="analyze up to N races without one")
    rc.add_argument("--budget", type=float, default=90.0, help="start no analysis after N seconds")
    rc.add_argument("--type", default="", help="trail, road or mixed")
    le = sub.add_parser("learn", help="learn the terrain from your runs")
    le.add_argument("--limit", type=int, default=0, help="at most N new runs (0 = all)")
    le.add_argument("--budget", type=float, default=0.0, help="start no run after N seconds")
    le.add_argument("--retry", action="store_true", help="retry runs that failed before")
    le.add_argument("--quiet", action="store_true", help="no progress lines")
    nl = sub.add_parser("notes", help="your trail notes")
    nl.add_argument("ref", nargs="?", default="", help="only those on this analysis")
    na = sub.add_parser("note-add", help="a note on a stretch of a saved analysis")
    na.add_argument("ref")
    na.add_argument("from_km", type=float)
    na.add_argument("to_km", type=float)
    na.add_argument("text", nargs="+")
    nd = sub.add_parser("note-delete", help="delete a trail note")
    nd.add_argument("id")
    for p in (ls, sh, rc, le, nl, na, nd):
        p.add_argument("--config", help="myrun config file")
    va = sub.add_parser("validate", help="check D+ against past races in the race log")
    va.add_argument("--min-dplus", type=float, default=150.0)
    va.add_argument("--limit", type=int, default=0)
    for p in (an, va):
        p.add_argument("--step", type=float, default=DEFAULT_STEP_M, help="resample step (m)")
        p.add_argument("--dem", default="copernicus", help="copernicus or none")
        p.add_argument("--config", help="myrun config file")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    cfg = load_config(args.config)

    if args.command == "validate":
        return validate(args, cfg)
    if args.command in ("list", "show", "races", "learn", "notes", "note-add", "note-delete"):
        from myrun.routes import tools
        try:
            if args.command == "learn":
                def progress(n, total, aid, state):
                    if not args.quiet:
                        print(f"{n}/{total} {aid}: {state}", file=sys.stderr, flush=True)
                print(tools.learn_text(cfg, limit=max(0, args.limit), budget_s=args.budget,
                                       retry=args.retry, progress=progress))
            elif args.command == "notes":
                print(tools.notes_text(cfg, args.ref))
            elif args.command == "note-add":
                print(tools.note_add_text(cfg, args.ref, args.from_km, args.to_km, " ".join(args.text)))
            elif args.command == "note-delete":
                print(tools.note_delete_text(cfg, args.id))
            elif args.command == "list":
                print(tools.list_text(cfg, args.query))
            elif args.command == "show":
                print(tools.show_text(cfg, args.ref, args.marks.replace(";", "\n"), args.target,
                                      args.start))
            else:
                print(tools.races_text(cfg, analyze_max=max(0, args.analyze), budget_s=args.budget,
                                       kind=args.type))
        except (ValueError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        except tools.terrain.Busy as exc:          # a scheduler's "skip, try next time"
            print(f"skipped: {exc}", file=sys.stderr)
            return 75
        return 0
    if args.command == "inbox":
        return _inbox(args, cfg)
    if args.command == "osm-tags":
        out = cfg.osm_way_tags or osm.default_path(cfg.cache_dir)
        count = osm.extract_way_tags(Path(args.pbf).expanduser(), out)
        print(f"{count} highway ways written to {out}")
        return 0
    try:
        if args.out or args.no_plot or args.dem != "copernicus":
            track = from_gpx(args.gpx) if args.gpx else from_activity(args.activity, cfg=cfg)
            result = analyze(track, step_m=args.step, dem=args.dem, surface=not args.no_surface,
                             cfg=cfg)
            save(result, args.out, cfg=cfg, plot=not args.no_plot, origin=args.origin)
        else:
            result, _ = run(gpx=args.gpx, activity=args.activity, cfg=cfg, step_m=args.step,
                            surface=not args.no_surface, origin=args.origin)
    except (TrackError, ValueError, OSError, DemError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(report(result))
    return 0


def _inbox(args, cfg) -> int:
    folder = Path(args.dir).expanduser() if args.dir else cfg.route_inbox
    if folder is None:
        print("error: no drop folder: pass --dir or set routes.inbox_dir", file=sys.stderr)
        return 2
    if not folder.is_dir():
        print(f"error: drop folder not found: {folder}", file=sys.stderr)
        return 2
    results, ignored = inbox.process(folder, cfg, surface=not args.no_surface, settle_s=args.settle)
    waiting = [p.name for p in inbox.scan(folder)[0]]
    if args.json:
        print(json.dumps({"folder": str(folder), "results": [r.as_dict() for r in results],
                          "ignored": ignored, "waiting": waiting}))
        return 0
    for r in results:
        print(f"{r.file}: {r.folder} ({r.distance_km} km, D+ {r.d_plus_m} m)" if r.ok
              else f"{r.file}: FAILED, {r.error} -> {r.moved_to}")
    if not results:
        print("nothing waiting")
    return 0


if __name__ == "__main__":
    sys.exit(main())
