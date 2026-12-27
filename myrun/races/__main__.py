"""Command line: `python -m myrun.races <command>`. Needs `races.dir` in the config.

list    [--year Y] [--type road|trail|mixed] [--status planned|done|dnf|dns] [--query TEXT]
show    RACE                  one race in full; RACE is an id, a date or part of the name
bests                         best official time per standard road distance
progress [--distance 5k|10k|half|marathon] [--race RACE [--headline]]
                              bests, repeated races, seasons and climb; --race: one race
                              in context; --headline: its one line, if it is notable
add     NAME DATE [field=value ...]
set     RACE field=value ...  [--if-empty] [--source NAME]   (field= clears a field)
delete  RACE
fill    [RACE]                the watch's time, distance, climb and links, for one race or all
sync    [--json]              planned races from the plan + fill + what is still open
pending [--days N] [--race RACE] [--json]
                              races run in the last N days (default 30) whose result is
                              incomplete; changes nothing. --race: that one race, whenever
attach  RACE FILE             a diploma (PDF or image), copied into the diplomas folder
import  FILE --columns YAML [--date-format FMT]
                              races from a CSV; YAML maps field: header. Repeatable.
export  [--out FILE]          the whole log as CSV (stdout by default)
fields                        the field names `add` and `set` take

Times are h:mm:ss or mm:ss, dates YYYY-MM-DD.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from myrun.config import ConfigError, load_config
from myrun.races import match, progress, store, tools


def _pairs(items: list[str]) -> dict:
    values = {}
    for item in items:
        field, sep, value = item.partition("=")
        if not sep or not field:
            raise store.RaceLogError(f"expected field=value, got {item!r}")
        values[field.strip()] = value
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m myrun.races", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list")
    p.add_argument("--year", type=int)
    p.add_argument("--type", default="", choices=("", *store.TYPES))
    p.add_argument("--status", default="", choices=("", *store.STATUSES))
    p.add_argument("--query", default="")
    p.add_argument("--limit", type=int, default=100)
    sub.add_parser("show").add_argument("race")
    sub.add_parser("bests")
    p = sub.add_parser("progress")
    p.add_argument("--distance", default="")
    p.add_argument("--race")
    p.add_argument("--headline", action="store_true")
    p = sub.add_parser("add")
    p.add_argument("name")
    p.add_argument("date")
    p.add_argument("values", nargs="*")
    p = sub.add_parser("set")
    p.add_argument("race")
    p.add_argument("values", nargs="+")
    p.add_argument("--if-empty", action="store_true")
    p.add_argument("--source", default="manual")
    sub.add_parser("delete").add_argument("race")
    sub.add_parser("fill").add_argument("race", nargs="?")
    sub.add_parser("sync").add_argument("--json", action="store_true")
    p = sub.add_parser("pending")
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--race")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("attach")
    p.add_argument("race")
    p.add_argument("file")
    p.add_argument("--source", default="manual")
    p.add_argument("--keep", action="store_true", help="do nothing when the race has a diploma")
    p = sub.add_parser("import")
    p.add_argument("file")
    p.add_argument("--columns", required=True)
    p.add_argument("--date-format")
    sub.add_parser("export").add_argument("--out")
    sub.add_parser("fields")
    args = parser.parse_args(argv)

    try:
        cfg = load_config()
        if args.command == "fields":
            for field, (kind, label) in store.FIELDS.items():
                print(f"{field}  ({kind})  {label}")
            return 0
        if args.command == "list":
            print(tools.list_text(cfg, year=args.year, kind=args.type, query=args.query,
                                  status=args.status, limit=args.limit))
        elif args.command == "show":
            print(tools.show_text(cfg, args.race))
        elif args.command == "bests":
            print(tools.bests_text(cfg))
        elif args.command == "progress":
            if args.headline:
                if not args.race:
                    raise store.RaceLogError("--headline needs --race")
                if text := progress.headline(cfg, args.race):
                    print(text)
            elif args.race:
                print(progress.race_text(cfg, args.race))
            else:
                print(progress.report_text(cfg, args.distance))
        elif args.command == "add":
            race_id = store.add(cfg, {"name": args.name, "date": args.date, **_pairs(args.values)})
            filled = match.fill(cfg, race_id)
            print(f"Added. {tools.show_text(cfg, str(race_id))}")
            if filled:
                print(f"\nFilled from the watch: {tools.changed_text(filled)}")
        elif args.command == "set":
            race = store.find(cfg, args.race)
            changed = store.update(cfg, race["id"], _pairs(args.values), source=args.source,
                                   only_empty=args.if_empty)
            print(f"[{race['id']}] {race['name']}: "
                  + (tools.changed_text(changed) if changed else "nothing changed"))
        elif args.command == "delete":
            race = store.delete(cfg, store.find(cfg, args.race)["id"])
            print(f"Deleted [{race['id']}] {race['date']} {race['name']}")
        elif args.command == "fill":
            if args.race:
                race = store.find(cfg, args.race)
                changed = match.fill(cfg, race["id"])
                print(f"[{race['id']}] {race['name']}: "
                      + (tools.changed_text(changed) if changed
                         else "nothing to fill (no matching run that day, or all there)"))
            else:
                done = match.fill_all(cfg)
                for race, changed in done:
                    print(f"[{race['id']}] {race['date']} {race['name']}: {tools.changed_text(changed)}")
                print(f"{len(done)} race(s) filled from the watch.")
        elif args.command == "sync":
            result = tools.sync(cfg)
            print(json.dumps(result) if args.json else tools.sync_text(result))
        elif args.command == "pending":
            only = store.find(cfg, args.race)["id"] if args.race else None
            rows = tools.pending(cfg, days=args.days, only=only)
            if args.json:
                print(json.dumps(rows))
            else:
                print(tools.sync_text({"planned": [], "filled": [], "overdue": [], "pending": rows}))
        elif args.command == "attach":
            race = store.find(cfg, args.race)
            name = store.attach_diploma(cfg, race["id"], path=Path(args.file), source=args.source,
                                        replace=not args.keep)
            print(f"[{race['id']}] {race['name']}: diploma {name}")
        elif args.command == "import":
            columns = yaml.safe_load(Path(args.columns).read_text()) or {}
            result = store.import_csv(cfg, Path(args.file), columns, args.date_format)
            print(f"{result['added']} added, {result['skipped']} already there, "
                  f"{len(result['failed'])} failed")
            for reason in result["failed"]:
                print(f"  {reason}")
            return 1 if result["failed"] else 0
        elif args.command == "export":
            frame = store.export_frame(cfg)
            if args.out:
                out = Path(args.out).expanduser()
                tmp = out.with_name(out.name + ".tmp")
                frame.to_csv(tmp, index=False)
                tmp.replace(out)
                print(f"{len(frame)} races written to {out}")
            else:
                frame.to_csv(sys.stdout, index=False)
    except (store.RaceLogError, ConfigError, OSError) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
