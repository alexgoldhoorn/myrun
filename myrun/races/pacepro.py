"""A race plan as a Garmin PacePro plan.

myrun never talks to Garmin. It writes a request, `<races.dir>/pacepro/<race>-<goal>.request.json`,
holding the plan in the form Garmin Connect keeps its own PacePro plans in. A small job of
yours (with `races.pacepro: true` in the config) sends it with your Garmin login and answers
with `<race>-<goal>.result.json`: {"ok": true, "id", "url", "at"} or {"ok": false, "error", "at"}.

The form is not a documented Garmin format; it is the one Connect returns for existing plans.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

from myrun.config import Config
from myrun.races import planner, store
from myrun.races.tools import clock

FOLDER = "pacepro"
NAME_MAX = 60          # chosen: Connect shows about this much
SPLIT_CHOICES = ("Every km", "The parts above")


def course_id(text) -> int | None:
    """The id in a Garmin Connect course link, or a bare id; None when empty."""
    raw = str(text or "").strip()
    if not raw:
        return None
    match = re.fullmatch(r"\d{1,15}", raw) or re.search(
        r"^https?://connect\.garmin\.com/\S*?course/(\d{1,15})(?:\D|$)", raw)
    if not match:
        raise planner.PlanError("That is not a Garmin Connect course link "
                                "(https://connect.garmin.com/app/course/…).")
    return int(match.group(match.lastindex or 0))


def payload(race: dict, goal: str, schedule: planner.Schedule, ends, *, per_km: bool,
            garmin_course: int | None = None) -> dict:
    """The plan as Garmin Connect stores it; `ends` are the kms where the splits end."""
    table = planner.splits(schedule, ends)
    metres = float(table["to_km"].iat[-1]) * 1000.0
    # Connect keeps whole seconds as the goal: the last split carries the rounding
    total = float(round(schedule.total_s))
    rows, before = [], 0.0
    for i, row in enumerate(table.itertuples(index=False)):
        cum = total if i == len(table) - 1 else round(float(row.cum_s), 3)
        rows.append({"cumulativeDistanceFromStart": round(row.to_km * 1000.0, 2),
                     "cumulativeTimeFromStart": cum,
                     "splitDistance": round(row.km * 1000.0, 2),
                     "splitAvgSpeed": round(row.km * 1000.0 / (cum - before), 6),
                     "bearing": None, "startPoint": None, "endPoint": None})
        before = cum
    # the goal first: a watch cuts long names; "(start 17:15)" and the like only take room
    short = re.sub(r"\s*\([^)]*\)", "", str(race["name"])).strip() or str(race["name"]).strip()
    name = f"{goal} {clock(total)} {short}"[:NAME_MAX].strip()
    return {"paceBandSummary": {
                "name": name, "courseId": garmin_course,
                "splitType": "DISTANCE_KILOMETER" if per_km else "ELEVATION",
                "distanceUnit": "KILOMETER", "totalDistance": round(metres, 2),
                "uphillEffort": 0.0, "pacingStrategy": 0.0, "goalTime": int(total),
                "goalSpeed": metres / total, "eventDate": None, "manualPaceEdit": True,
                "elevationSegmentationTolerance": 50.0, "elevationSegmentMinLength": 1700.0,
                "paceFactor": 2.0},
            "paceBandSplits": rows}


# ---- requests and answers -----------------------------------------------------------------

def _path(cfg: Config, race_id: int, goal: str, kind: str) -> Path:
    if goal not in planner.GOALS:
        raise planner.PlanError(f"unknown goal {goal!r}")
    return store._require_dir(cfg) / FOLDER / f"{int(race_id)}-{goal}.{kind}.json"


def request(cfg: Config, race_id: int, goal: str, body: dict) -> Path:
    """Ask for this plan to be made. A request still waiting is replaced; the old answer goes."""
    path = _path(cfg, race_id, goal, "request")
    path.parent.mkdir(parents=True, exist_ok=True)
    _path(cfg, race_id, goal, "result").unlink(missing_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"at": datetime.now().isoformat(timespec="seconds"),
                               "payload": body}, ensure_ascii=False))
    os.replace(tmp, path)
    return path


def status(cfg: Config, race_id: int, goal: str) -> dict:
    """{"state": "none" | "waiting" | "done" | "failed", ...the answer}."""
    waiting = _path(cfg, race_id, goal, "request")
    if waiting.is_file():
        return {"state": "waiting", "since": datetime.fromtimestamp(waiting.stat().st_mtime)}
    try:
        answer = json.loads(_path(cfg, race_id, goal, "result").read_text())
    except (OSError, ValueError):
        # The job renames the request while it works on it.
        busy = _path(cfg, race_id, goal, "sending")
        if busy.is_file():
            return {"state": "waiting", "since": datetime.fromtimestamp(busy.stat().st_mtime)}
        return {"state": "none"}
    return {**answer, "state": "done" if answer.get("ok") else "failed"}
