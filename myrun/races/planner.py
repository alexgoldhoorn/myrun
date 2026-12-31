"""A race plan with three goals: A (all goes well), B (realistic) and C (still content).

A plan cuts the race into parts and gives each part a pace per goal. The goal time is shared
out by effort: on a flat course every kilometre weighs the same, on a course with a profile
(a saved route analysis) a kilometre weighs what its gradient costs you, from the grade curve
learned from your own runs, or km-effort (100 m of climb = 1 km) without one. A goal can be
run with a faster second half, and a pace you set for a part is kept: the other parts then
take up the difference, or, with `hold_total` off, the total time moves.

Everything here is a pure function of its arguments. A plan is a plain dict (see `empty`),
stored as JSON by `store.save_plan`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from myrun.races import context, store
from myrun.races.tools import clock, pace
from myrun.routes import similar
from myrun.routes.plan import CLIMB_M_PER_KM, parse_marks
from myrun.routes.profile import climb_totals

GOALS = ("A", "B", "C")
GOAL_TEXT = {"A": "if all goes well", "B": "realistic", "C": "still content"}
STEP_KM = 0.01
GRADE_WINDOW_M = 100.0        # the gradient is measured over this, as the learned curve is
MAX_FINISH_PCT = 6.0          # chosen: a second half more than 6 % faster is not a race plan
PACE_LIMITS_S = (120.0, 1800.0)       # 2:00 to 30:00 per km: outside it, a typing mistake
# Chosen: from here a course is planned from hilly results, not from flat ones.
HILLY_M_PER_KM = 15.0
# What 100 m of climb costs on the road, in flat km. Measured: a learned grade curve over 28
# road courses of 5 to 13 m/km gave 0.13 to 0.25, since most of the climb is run down again.
ROAD_KM_PER_100M = 0.2
# Chosen: a year and a few weeks. A yearly race moves by days, and last year's edition is the
# result that says most about this one, so it must not drop out just before race day.
RESULT_MAX_AGE_DAYS = 400
MIN_HISTORY = 5               # results needed before your own spread replaces the default one
DEFAULT_SPREAD_PCT = (-1.0, 1.0, 3.0)  # chosen: A, B, C against the expected time

PART_CHOICES = ("Every km", "Every 5 km", "Halves", "My own")


class PlanError(ValueError):
    """The plan cannot be worked out: the text is for the page."""


def empty(distance_km: float | None = None) -> dict:
    return {"distance_km": distance_km, "parts": default_parts(distance_km), "marks": "",
            "route": None, "garmin_course": None, "hold_total": True,
            "goals": {g: {"time_s": None, "finish_pct": 0.0, "paces": {}} for g in GOALS}}


def merged(saved: dict | None, distance_km: float | None = None) -> dict:
    """A saved plan over the defaults, so one written by an older version still opens."""
    plan = empty((saved or {}).get("distance_km") or distance_km)
    for key, value in (saved or {}).items():
        if key != "goals" and key in plan and value is not None:
            plan[key] = value
    for goal in GOALS:
        plan["goals"][goal].update(((saved or {}).get("goals") or {}).get(goal) or {})
    if plan["parts"] not in PART_CHOICES:
        plan["parts"] = default_parts(plan["distance_km"])
    return plan


def default_parts(distance_km: float | None) -> str:
    return "Every km" if not distance_km or distance_km <= 12 else "Every 5 km"


# ---- the course ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Course:
    """The effort along the course: `km` from the start and, up to there, the summed weight
    (one flat kilometre = 1). `points` is the route on the same kilometres, or None."""
    km: np.ndarray
    weight: np.ndarray
    points: pd.DataFrame | None = None

    @property
    def distance_km(self) -> float:
        return float(self.km[-1])


def flat_course(distance_km: float) -> Course:
    if not distance_km or not np.isfinite(distance_km) or distance_km <= 0:
        raise PlanError("Give the distance of the race.")
    km = np.linspace(0.0, distance_km, max(2, int(round(distance_km / STEP_KM)) + 1))
    return Course(km, km.copy())


def grade_cost(grade_pct: np.ndarray, curve: pd.Series | None) -> np.ndarray:
    """What a kilometre at this gradient costs against a flat one."""
    if curve is not None and len(curve):
        curve = curve.sort_index()
        values = curve.to_numpy(float)
        level = float(np.interp(0.0, curve.index.to_numpy(float), values)) or 1.0
        return np.interp(grade_pct, curve.index.to_numpy(float), values) / level
    return 1.0 + np.clip(grade_pct, 0, None) / 100.0 * 1000.0 / CLIMB_M_PER_KM


def route_course(points: pd.DataFrame, distance_km: float, curve: pd.Series | None = None,
                 factors=None) -> Course:
    """The effort along a saved route, stretched to the race's distance (a watch or a GPX
    rarely measures exactly the official one). `factors` (one per point, NaN = unknown) is how
    much slower than the gradient you have been there before (terrain.point_factors)."""
    flat_course(distance_km)                                  # the same check on the distance
    metres = points["dist_m"].to_numpy(float)
    ele = points["ele"].to_numpy(float)
    if len(metres) < 2 or metres[-1] <= 0:
        return flat_course(distance_km)
    ok = np.isfinite(ele)
    ele = np.interp(metres, metres[ok], ele[ok]) if ok.sum() >= 2 else np.zeros(len(metres))
    middle = (metres[:-1] + metres[1:]) / 2
    low = np.clip(middle - GRADE_WINDOW_M / 2, metres[0], metres[-1])
    high = np.clip(middle + GRADE_WINDOW_M / 2, metres[0], metres[-1])
    grade = (np.interp(high, metres, ele) - np.interp(low, metres, ele)) / (high - low) * 100.0
    cost = grade_cost(grade, curve)
    if factors is not None:
        known = np.asarray(factors, dtype=float)[:-1]
        cost = cost * np.where(np.isfinite(known), known, 1.0)
    km = metres / metres[-1] * distance_km
    weight = np.concatenate([[0.0], np.cumsum(np.diff(km) * cost)])
    return Course(km, weight, points.assign(km=km, ele=ele))


# ---- parts --------------------------------------------------------------------------------

def parts(distance_km: float, choice: str, marks: str = "") -> pd.DataFrame:
    """One row per part: part (its name), from_km, to_km, km."""
    if choice == "My own":
        ends = [(m["km"], m["name"]) for m in parse_marks(marks, distance_km)]
    else:
        step = {"Every km": 1.0, "Every 5 km": 5.0, "Halves": distance_km / 2}.get(choice)
        if step is None:
            raise PlanError(f"Unknown parts: {choice}.")
        count = int(np.ceil(distance_km / step - 1e-9))
        ends = [(step * i, "") for i in range(1, count)]
    # a mark twice at one place, or a hair before the finish, would make a part of no length
    kept, last = [], 0.0
    for km, name in ends:
        if km - last >= STEP_KM and distance_km - km >= STEP_KM:
            kept.append((km, name))
            last = km
    kept.append((distance_km, "Finish" if choice == "My own" else ""))
    names = [name for _, name in kept]                  # two aid stations are two parts
    kept = [(km, f"{name} ({_km(km)} km)" if name and names.count(name) > 1 else name)
            for km, name in kept]
    rows, start = [], 0.0
    for km, name in kept:
        rows.append({"part": name if choice == "My own" else f"{_km(start)}-{_km(km)} km",
                     "from_km": start, "to_km": km, "km": km - start})
        start = km
    return pd.DataFrame(rows)


def _km(km: float) -> str:
    return f"{km:.2f}".rstrip("0").rstrip(".")


def pin_key(from_km: float, to_km: float) -> str:
    """How a pace set by hand names its part. Both ends, so a pace for km 4-5 is not taken for
    the pace of 0-5 km when the race is cut into other parts."""
    return f"{from_km:.2f}-{to_km:.2f}"


def pin_keys(table: pd.DataFrame) -> list[str]:
    return [pin_key(a, b) for a, b in zip(table["from_km"], table["to_km"])]


# ---- times --------------------------------------------------------------------------------

def _with_finish(course: Course, finish_pct: float) -> np.ndarray:
    """The summed weight with the second half `finish_pct` % faster than the first, as a
    steady change of pace over the race rather than a jump halfway."""
    pct = float(np.clip(finish_pct or 0.0, -MAX_FINISH_PCT, MAX_FINISH_PCT))
    if not pct:
        return course.weight
    share = course.km / course.distance_km
    middle = (share[:-1] + share[1:]) / 2
    drift = 1.0 + 2.0 * pct / 100.0 * (0.5 - middle)
    return np.concatenate([[0.0], np.cumsum(np.diff(course.weight) * drift)])


@dataclass(frozen=True)
class Schedule:
    """One goal worked out: seconds from the start at every point of the course."""
    km: np.ndarray
    seconds: np.ndarray
    pinned: frozenset

    @property
    def total_s(self) -> float:
        return float(self.seconds[-1])

    def at(self, km) -> np.ndarray:
        return np.interp(km, self.km, self.seconds)


def schedule(course: Course, table: pd.DataFrame, goal: dict, hold_total: bool = True) -> Schedule:
    """Works out one goal ({time_s, finish_pct, paces}). PlanError when it cannot be done."""
    total = goal.get("time_s")
    if not total or total <= 0:
        raise PlanError("no goal time")
    weight = _with_finish(course, goal.get("finish_pct") or 0.0)
    ends = table["to_km"].to_numpy(float)
    edges = np.concatenate([[0.0], ends])
    share = np.diff(np.interp(edges, course.km, weight))
    length = np.diff(edges)
    fixed = goal.get("paces") or {}
    keys = pin_keys(table)
    pinned = np.array([fixed.get(key) or np.nan for key in keys], dtype=float) * length
    is_pinned = np.isfinite(pinned)
    even = share / share.sum() * total
    if hold_total and is_pinned.any():
        left = total - pinned[is_pinned].sum()
        if is_pinned.all():
            seconds = pinned                             # nothing left to adjust: the sum rules
        elif left <= 0 or left / length[~is_pinned].sum() < PACE_LIMITS_S[0]:
            raise PlanError("the paces you set leave too little time for the rest")
        else:
            seconds = np.where(is_pinned, pinned, share / share[~is_pinned].sum() * left)
    else:
        seconds = np.where(is_pinned, pinned, even)
    # inside a part the time follows the effort, so a climb within it is still slower
    grid = np.union1d(course.km, edges)
    at = np.interp(grid, course.km, weight)
    begin = np.interp(edges[:-1], course.km, weight)
    part = np.clip(np.searchsorted(edges, grid, side="left") - 1, 0, len(ends) - 1)
    before = np.concatenate([[0.0], np.cumsum(seconds)])
    times = before[part] + (at - begin[part]) / share[part] * seconds[part]
    return Schedule(grid, times, frozenset(k for k, p in zip(keys, is_pinned) if p))


def splits(plan_schedule: Schedule, ends) -> pd.DataFrame:
    """to_km, km, seconds, cum_s and pace_s (per km) for parts that end at `ends`."""
    ends = np.asarray(ends, dtype=float)
    cum = plan_schedule.at(ends)
    seconds = np.diff(np.concatenate([[0.0], cum]))
    km = np.diff(np.concatenate([[0.0], ends]))
    return pd.DataFrame({"to_km": ends, "km": km, "seconds": seconds, "cum_s": cum,
                         "pace_s": seconds / km})


def km_ends(distance_km: float) -> np.ndarray:
    return parts(distance_km, "Every km")["to_km"].to_numpy(float)


def climbs(course: Course, table: pd.DataFrame) -> pd.DataFrame | None:
    """d_plus_m and d_minus_m per part, or None without a profile."""
    if course.points is None:
        return None
    km, ele = course.points["km"].to_numpy(float), course.points["ele"].to_numpy(float)
    rows = []
    for a, b in zip(table["from_km"], table["to_km"]):
        inside = ele[(km >= a - 1e-9) & (km <= b + 1e-9)]
        up, down = climb_totals(inside) if len(inside) > 1 else (0.0, 0.0)
        rows.append({"d_plus_m": up, "d_minus_m": down})
    return pd.DataFrame(rows, index=table.index)


def total_climb(course: Course) -> float | None:
    """The climb of the whole course: not the sum over the parts, which depends on the cuts."""
    return None if course.points is None else float(climb_totals(course.points["ele"].to_numpy(float))[0])


def goals_text(plan: dict | None) -> list[tuple[str, str]]:
    """[("A", "1:32:00, 4:22/km"), ...] for the goals with a time in a saved plan."""
    plan = plan or {}
    out = []
    for goal in GOALS:
        seconds = ((plan.get("goals") or {}).get(goal) or {}).get("total_s")
        if seconds:
            out.append((goal, f"{clock(seconds)}, {pace(seconds, plan.get('distance_km'))}"))
    return out


# ---- typed values -------------------------------------------------------------------------

def parse_time(text) -> float | None:
    """A goal time: '41:30', '1:32:00', '1h32m'. None when empty; PlanError when unreadable
    or when it has no colon or letter ('90' could be minutes or seconds)."""
    raw = str(text or "").strip()
    if not raw:
        return None
    if re.fullmatch(r"[\d.]+", raw):
        raise PlanError(f"{raw}: write the time as mm:ss or h:mm:ss")
    try:
        return store.parse_duration(raw)
    except store.RaceLogError:
        raise PlanError(f"{raw}: write the time as mm:ss or h:mm:ss") from None


def parse_pace(text) -> float | None:
    """A pace as seconds per km from '4:21' or '4.21'; None when empty."""
    raw = re.sub(r"\s*(/|min/)\s*km$", "", str(text or "").strip())
    if not raw:
        return None
    match = re.fullmatch(r"(\d{1,2})[:.](\d{2})", raw)
    if not match or int(match.group(2)) > 59:
        raise PlanError(f"{raw}: write a pace as m:ss")
    seconds = int(match.group(1)) * 60.0 + int(match.group(2))
    if not PACE_LIMITS_S[0] <= seconds <= PACE_LIMITS_S[1]:
        raise PlanError(f"{raw} per km is outside {PACE_LIMITS_S[0] / 60:.0f}:00 to "
                        f"{PACE_LIMITS_S[1] / 60:.0f}:00")
    return seconds


def by_likeness(race_name: str, names: dict[str, str]) -> list[str]:
    """The keys of `names` with the ones that share a telling word with the race first: a word
    counts more the fewer names have it ("terrassa" over "mitja")."""
    words = {key: {w for w in store._fold(name).split() if len(w) >= 4 and not w.isdigit()}
             for key, name in names.items()}
    race = set(store._fold(race_name).split())

    def score(key: str) -> float:
        return sum(1 / sum(w in other for other in words.values()) for w in words[key] & race)
    return sorted(names, key=score, reverse=True)


# ---- goal times to start from -------------------------------------------------------------

def _rounded(seconds: float) -> float:
    step = 10 if seconds < 3600 else 30
    return float(round(seconds / step) * step)


def is_hilly(kind, distance_km: float, climb_m) -> bool:
    """Whether a race is compared by km-effort rather than as a road race."""
    climb = 0.0 if store.is_empty(climb_m) else float(climb_m)
    return kind in ("trail", "mixed") or climb / distance_km >= HILLY_M_PER_KM


def climb_factor(extra_m_per_km: float) -> float:
    """How much slower a road race gets with this much more climb per km (below 1: less)."""
    return 1 + extra_m_per_km / 100 * ROAD_KM_PER_100M


def suggest(races: pd.DataFrame, distance_km: float | None, climb_m: float | None = None,
            kind: str | None = None, today: pd.Timestamp | None = None) -> dict | None:
    """{"A", "B", "C": seconds, "basis": text} from your own results, or None.

    On the road: your best result of the last year at the nearest distance, scaled to this
    one (Riegel), corrected for the difference in climb, and moved by how your races ended up
    against that same estimate before (the 25th, 50th and 75th percentile). On a trail or a
    hilly course: the pace per km-effort of the races most like it."""
    if not distance_km or races is None or races.empty:
        return None
    today = (today or pd.Timestamp.now()).normalize() + pd.Timedelta(days=1)   # today's race counts
    if is_hilly(kind, distance_km, climb_m):
        if climb_m is None:
            return None
        alike = similar.races_like(races[races["status"] == "done"], distance_km, climb_m)
        times = similar.estimate(alike, distance_km, climb_m)
        if times is None:
            return None
        basis = f"the {len(alike)} races in your log most like it in distance and climb"
    else:
        found = context.best_basis(context._road_results(races), today, distance_km,
                                   RESULT_MAX_AGE_DAYS)
        if found is None:
            return None
        expected, best = found
        result_km = float(best["distance_km"])
        basis = f"your best of the last year, {result_km:g} km in {clock(best['official_time_s'])}"
        best_climb = races.loc[races["id"] == best["id"], "elevation_m"].iloc[0]
        if not store.is_empty(climb_m) and not store.is_empty(best_climb):
            extra = climb_m / distance_km - best_climb / result_km         # m per km
            expected *= climb_factor(extra)
            if abs(extra) >= 1:
                basis += f", corrected for {abs(extra):.0f} m/km {'more' if extra > 0 else 'less'} climb"
        past = context.predictions(races)["diff_pct"]
        own = len(past) >= MIN_HISTORY
        spread = past.quantile([0.25, 0.5, 0.75]).tolist() if own else DEFAULT_SPREAD_PCT
        times = [expected * (1 + pct / 100) for pct in spread]
        if own:
            basis += f", and how {len(past)} earlier races went against that estimate"
        if distance_km > 1.5 * result_km:
            basis += ". That race was much shorter, so these times are probably too fast"
    a, b, c = (_rounded(t) for t in times)
    step = 10 if a < 3600 else 30
    b = max(b, a + step)
    return {"A": a, "B": b, "C": max(c, b + step), "basis": basis}
