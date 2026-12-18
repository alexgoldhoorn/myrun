"""Terrain learned from your own runs: where you run slower than the gradient explains.

Maps miss most of what makes a trail slow: loose stones, roots, sand, holes, a path grown
over with bushes. Your recorded runs do not: on such a stretch you are slower than your
usual pace for that gradient. This module measures that, per place, from every run with GPS.

How (all numbers are ratios, so fitness, effort and the kind of run cancel out):

1. Each run is resampled to 10 m steps with terrain heights and the OSM way under each step
   (the analyzer's own pipeline). Kept per step: moving seconds, gradient over 100 m, way.
2. Your grade curve: for each 2 % gradient band, the median of (step pace / that run's flat
   pace). It is yours: how much a climb slows you and how much a descent speeds you up.
3. Per step, actual pace / (curve at its gradient) gives how fast you were "for the grade";
   divided by the rolling median of that over the surrounding 5 km, it says how much slower
   this spot was than the running around it (so tiredness and warm-up drop out).
4. Per place (the OSM way and a ~100 m cell; a spot off the map has way 0) and per run:
   the median of the steps' log(actual / expected) seconds. A median, like the baseline:
   step paces are skewed (a slow step is much slower, a fast one only a little faster), so
   a mean would call ordinary ground slow. A visit shorter than MIN_VISIT_M is left out
   (a crossing). Per place: the median over runs, and how many runs.

Limits: a slow stretch much longer than half the baseline (2.5 km), or a run entirely on
technical ground, becomes its own reference and looks ordinary. An interval session makes
its recoveries look slow; the median over runs and MIN_RUNS keep one such run from
counting.

A factor of 1.25 means: here you were 25 % slower than the gradient and your pace around it
predict. It is a hint, not a cause: a stop to tie a shoe, a crossing or a crowd look the same
in one run, so a place needs at least MIN_RUNS runs to be shown.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from myrun.config import RUN_SPORTS, Config
from myrun.routes import store
from myrun.routes.effort import step_seconds
from myrun.routes.profile import centred_grade

log = logging.getLogger(__name__)

TRAIL_DIR = "_trail"
STEPS = "steps.parquet"
LEARNED = "learned.parquet"
CURVE = "curve.json"
DONE = "done.json"
# Chosen (by Claude): ~100 m cells (latitude 0.0009 deg; longitude 0.0012 deg is ~100 m at
# 42 N). Small enough to tell one stretch of a long path from the next, large enough that
# GPS noise of 10-20 m keeps a run in the same cell.
CELL_LAT = 0.0009
CELL_LON = 0.0012
GRADE_BAND = 2.0           # % per band of the grade curve
GRADE_LIMIT = 40.0         # steeper bands are merged into the last one
FLAT_PCT = 3.0             # |gradient| below this is "flat" for a run's own reference pace
# The surrounding running a spot is compared with: long enough that a slow stretch of up to
# ~2 km does not become its own reference, short enough to follow tiredness over a long run.
BASELINE_M = 5000.0
MIN_STEPS_RUN = 100        # a run shorter than 1 km teaches nothing
MIN_RUNS = 3               # a place needs this many runs before it is shown
MIN_VISIT_M = 50.0         # one run's visit to a place counts from this many metres
RATIO_CLIP = (0.5, 3.0)    # one run's factor at one place is clipped to this (GPS jumps)
# A run faster than this (min/km over the whole run) is a GPS error or a vehicle.
MIN_PACE_MIN_KM = 2.5
SLOW = 1.15                # a stretch at least this much slower is listed as a slow spot
STRETCH_M = 200.0          # ... when it is at least this long


def trail_dir(cfg: Config | None = None) -> Path:
    return store.routes_dir(cfg) / TRAIL_DIR


# ---- keys -----------------------------------------------------------------------------------

def place_keys(lat, lon, way) -> tuple[np.ndarray, np.ndarray]:
    """(way, cell) for each point; way 0 where no OSM way was matched."""
    way = pd.to_numeric(pd.Series(way), errors="coerce").fillna(0).astype("int64").to_numpy()
    cy = np.floor(np.asarray(lat, dtype=float) / CELL_LAT).astype("int64")
    cx = np.floor(np.asarray(lon, dtype=float) / CELL_LON).astype("int64")
    cell = cy * 1_000_000 + cx
    return way, cell


# ---- 1. steps of one run ----------------------------------------------------------------------

def run_steps(points: pd.DataFrame, step_m: float) -> pd.DataFrame | None:
    """One row per 10 m step of a recorded run: m, secs, grade_pct, way, cell. None without
    times, or when the run is too short or too fast to be a run."""
    secs = step_seconds(points)
    if secs is None or len(secs) < MIN_STEPS_RUN:
        return None
    m = np.diff(points["dist_m"].to_numpy())
    total_min_km = secs.sum() / 60.0 / (m.sum() / 1000.0) if m.sum() > 0 else 0.0
    if total_min_km < MIN_PACE_MIN_KM:
        return None
    grade = centred_grade(points["ele"].to_numpy(), step_m)[:-1]
    way = points["way_id"].to_numpy()[:-1] if "way_id" in points else np.zeros(len(m))
    w, c = place_keys(points["lat"].to_numpy()[:-1], points["lon"].to_numpy()[:-1], way)
    df = pd.DataFrame({"m": m, "secs": secs, "grade_pct": grade, "way": w, "cell": c})
    return df[(df["m"] > 0) & (df["secs"] > 0)].reset_index(drop=True)


# ---- 2-4. learning ----------------------------------------------------------------------------

def _band(grade: pd.Series | np.ndarray) -> np.ndarray:
    g = np.clip(np.asarray(grade, dtype=float), -GRADE_LIMIT, GRADE_LIMIT)
    return np.round(g / GRADE_BAND) * GRADE_BAND


def grade_curve(steps: pd.DataFrame) -> pd.Series:
    """Relative pace per gradient band (1.0 = your flat pace), from every run's steps."""
    pace = steps["secs"] / steps["m"]
    flat = steps["grade_pct"].abs() < FLAT_PCT
    ref = pace[flat].groupby(steps.loc[flat, "activity_id"]).median()
    rel = pace / steps["activity_id"].map(ref)
    ok = rel.notna() & np.isfinite(rel)
    curve = rel[ok].groupby(_band(steps.loc[ok, "grade_pct"])).median()
    counts = rel[ok].groupby(_band(steps.loc[ok, "grade_pct"])).size()
    curve = curve[counts >= 50]
    full = pd.Series(np.nan, index=np.arange(-GRADE_LIMIT, GRADE_LIMIT + GRADE_BAND, GRADE_BAND))
    full.update(curve)
    full = full.interpolate(limit_direction="both")
    if full.isna().all():
        full[:] = 1.0
    return full.rolling(3, center=True, min_periods=1).mean()


def _expected(steps: pd.DataFrame, curve: pd.Series) -> np.ndarray:
    """Expected seconds of each step: the curve at its gradient x the run's pace around it."""
    rel_curve = curve.reindex(_band(steps["grade_pct"])).to_numpy()
    for_grade = (steps["secs"] / steps["m"]).to_numpy() / rel_curve      # s/m "on the flat"
    out = np.empty(len(steps))
    window = max(10, int(BASELINE_M / max(1.0, float(steps["m"].median()))))
    for _, idx in steps.groupby("activity_id", sort=False).indices.items():
        base = pd.Series(for_grade[idx]).rolling(window, center=True, min_periods=window // 6) \
            .median().bfill().ffill().to_numpy()
        out[idx] = base * rel_curve[idx] * steps["m"].to_numpy()[idx]
    return out


def learn(steps: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """The grade curve and, per place (way, cell): factor, runs, metres."""
    if steps.empty:
        return pd.Series(dtype=float), pd.DataFrame(columns=["way", "cell", "factor", "runs", "m"])
    curve = grade_curve(steps)
    steps = steps.assign(expected=_expected(steps, curve))
    steps = steps[steps["expected"] > 0]
    steps = steps.assign(log_ratio=np.log(np.clip(steps["secs"] / steps["expected"], *RATIO_CLIP)))
    per_run = steps.groupby(["activity_id", "way", "cell"], sort=False).agg(
        log_ratio=("log_ratio", "median"), m=("m", "sum")).reset_index()
    per_run = per_run[per_run["m"] >= MIN_VISIT_M]
    table = per_run.groupby(["way", "cell"]).agg(
        log_factor=("log_ratio", "median"), runs=("activity_id", "nunique"), m=("m", "sum")
    ).reset_index()
    table["factor"] = np.exp(table["log_factor"])
    return curve, table[["way", "cell", "factor", "runs", "m"]]


# ---- the files ----------------------------------------------------------------------------

def _read_done(folder: Path) -> dict:
    try:
        return json.loads((folder / DONE).read_text())
    except (OSError, ValueError):
        return {}


def load_learned(cfg: Config | None = None) -> pd.DataFrame | None:
    path = trail_dir(cfg) / LEARNED
    try:
        return pd.read_parquet(path) if path.is_file() else None
    except (OSError, ValueError):
        return None


def load_curve(cfg: Config | None = None) -> pd.Series | None:
    try:
        raw = json.loads((trail_dir(cfg) / CURVE).read_text())
    except (OSError, ValueError):
        return None
    return pd.Series({float(k): v for k, v in raw.items()}).sort_index()


def candidate_runs(cfg: Config) -> pd.DataFrame:
    """Runs (Run, TrailRun) with GPS, newest first: activity_id (bare digits), start."""
    from contextlib import closing

    from myrun.stravadb import open_db
    marks = ",".join("?" * len(RUN_SPORTS))
    with closing(open_db(cfg)) as conn:
        rows = conn.execute(
            "SELECT a.activityId, a.startDateTime FROM Activity a JOIN ActivityStream s "
            "ON s.activityId = a.activityId AND s.streamType = 'latlng' "
            f"WHERE a.sportType IN ({marks}) ORDER BY a.startDateTime DESC", RUN_SPORTS).fetchall()
    return pd.DataFrame([(str(a).removeprefix("activity-"), s) for a, s in rows],
                        columns=["activity_id", "start"])


def collect(cfg: Config, *, limit: int = 0, budget_s: float = 0.0, retry: bool = False,
            progress=None) -> dict:
    """Adds the steps of runs not seen yet to steps.parquet (newest first), then relearns.
    `limit` / `budget_s` (0 = no limit) cap one call; returns counts. Raises Busy when
    another collect is running."""
    with locked(cfg, wait=False):
        return _collect(cfg, limit=limit, budget_s=budget_s, retry=retry, progress=progress)


def _collect(cfg, *, limit, budget_s, retry, progress) -> dict:
    import time

    from myrun.routes.analyze import analyze
    from myrun.routes.track import from_activity

    folder = trail_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    done = _read_done(folder)
    todo = [a for a in candidate_runs(cfg)["activity_id"]
            if a not in done or (retry and done[a] != "ok")]
    if limit:
        todo = todo[:limit]
    start, new, added, failed = time.monotonic(), [], 0, 0
    path = folder / STEPS
    old = pd.read_parquet(path) if path.is_file() else None
    if old is not None and retry:          # a retried run must not be counted twice
        old = old[~old["activity_id"].isin(todo)]

    def flush():
        nonlocal old, new
        if new:
            old = pd.concat([d for d in (old, *new) if d is not None], ignore_index=True)
            old.to_parquet(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
            new = []
        (folder / (DONE + ".tmp")).write_text(json.dumps(done))
        (folder / (DONE + ".tmp")).replace(folder / DONE)

    for n, aid in enumerate(todo, 1):
        if budget_s and time.monotonic() - start > budget_s:
            break
        try:
            a = analyze(from_activity(aid, cfg=cfg), cfg=cfg)
            steps = run_steps(a.points, a.step_m)
            if steps is None:
                done[aid] = "skipped: no times, too short or too fast"
            else:
                new.append(steps.assign(activity_id=aid))
                done[aid] = "ok"
                added += 1
        except Exception as exc:                  # one bad track never stops the rest
            done[aid] = f"error: {exc}"[:200]
            failed += 1
        if progress:
            progress(n, len(todo), aid, done[aid])
        if n % 25 == 0:
            flush()
    flush()
    relearn(cfg, old)
    return {"added": added, "failed": failed, "seen": len(done),
            "waiting": len([a for a in candidate_runs(cfg)["activity_id"] if a not in done])}


def relearn(cfg: Config, steps: pd.DataFrame | None = None) -> pd.DataFrame | None:
    folder = trail_dir(cfg)
    if steps is None:
        path = folder / STEPS
        if not path.is_file():
            return None
        steps = pd.read_parquet(path)
    curve, table = learn(steps)
    tmp = folder / (LEARNED + ".tmp")
    table.to_parquet(tmp, index=False)
    tmp.replace(folder / LEARNED)
    tmp = folder / (CURVE + ".tmp")
    tmp.write_text(json.dumps({f"{k:g}": round(float(v), 4) for k, v in curve.items()}))
    tmp.replace(folder / CURVE)
    return table


class Busy(RuntimeError):
    """Another process holds the lock on the trail folder."""


def locked(cfg: Config | None = None, *, wait: bool = True, name: str = ".lock"):
    """An exclusive lock on `_trail/` (flock: between the host CLI, the MCP tools and the
    dashboard container, which share the folder). Raises Busy when `wait` is False and the
    lock is taken."""
    import contextlib
    import fcntl

    @contextlib.contextmanager
    def _lock():
        folder = trail_dir(cfg)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / name, "a") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError as exc:
                raise Busy(f"{name}: another process holds the trail folder") from exc
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    return _lock()


# ---- using it on a route --------------------------------------------------------------------

def point_factors(points: pd.DataFrame, learned: pd.DataFrame | None) -> pd.DataFrame:
    """Per route point: factor (NaN where unknown) and runs. A point matches its own OSM way
    and cell; a point without a way (a GPX off the map, an analysis saved without ways) takes
    the cell over all ways, weighted by runs."""
    n = len(points)
    out = pd.DataFrame({"factor": np.full(n, np.nan), "runs": np.zeros(n, dtype=int)},
                       index=points.index)
    if learned is None or learned.empty or not n:
        return out
    known = learned[learned["runs"] >= MIN_RUNS]
    if known.empty:
        return out
    way = points["way_id"] if "way_id" in points else pd.Series(0, index=points.index)
    w, c = place_keys(points["lat"], points["lon"], way)
    exact = known.set_index(["way", "cell"])
    idx = pd.MultiIndex.from_arrays([w, c])
    hit = exact.reindex(idx)
    by_cell = known.assign(lf=np.log(known["factor"]) * known["runs"]).groupby("cell").agg(
        lf=("lf", "sum"), runs=("runs", "sum"))
    by_cell["factor"] = np.exp(by_cell["lf"] / by_cell["runs"])
    by_cell["runs"] = known.groupby("cell")["runs"].max()        # the same runs, not a sum
    cell_hit = by_cell.reindex(c)
    use_cell = (w == 0)
    out["factor"] = np.where(use_cell, cell_hit["factor"].to_numpy(), hit["factor"].to_numpy())
    out["runs"] = np.where(use_cell, cell_hit["runs"].fillna(0).to_numpy(),
                           hit["runs"].fillna(0).to_numpy()).astype(int)
    return out


def section_terrain(points: pd.DataFrame, sections: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Per section: slower_pct (+18 = 18 % slower than the gradient says; NaN when under a
    third of it is known) and known (share of the section your runs cover)."""
    d = points["dist_m"].to_numpy() / 1000.0
    f = factors["factor"].to_numpy()
    rows = []
    for s in sections.itertuples():
        sel = (d >= s.from_km - 1e-9) & (d < s.to_km - 1e-9)
        vals = f[sel]
        known = float(np.isfinite(vals).mean()) if sel.any() else 0.0
        pct = float(np.exp(np.nanmean(np.log(vals))) - 1) * 100 if known >= 1 / 3 else np.nan
        rows.append({"slower_pct": pct, "known": known})
    return pd.DataFrame(rows, index=sections.index)


def slow_stretches(points: pd.DataFrame, factors: pd.DataFrame) -> list[dict]:
    """Stretches of at least STRETCH_M where you were at least SLOW times slower: from_km,
    to_km, slower_pct, runs. Slowest first."""
    if factors["factor"].notna().sum() == 0:
        return []
    step = float(np.median(np.diff(points["dist_m"]))) if len(points) > 1 else 10.0
    n = max(1, int(STRETCH_M / step))
    smooth = np.exp(pd.Series(np.log(factors["factor"].to_numpy()))
                    .rolling(n, center=True, min_periods=max(1, n // 2)).mean().to_numpy())
    slow = np.nan_to_num(smooth, nan=0.0) >= SLOW
    d = points["dist_m"].to_numpy() / 1000.0
    out, i = [], 0
    while i < len(slow):
        if not slow[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(slow) and slow[j + 1]:
            j += 1
        if (j - i + 1) * step >= STRETCH_M:
            f = factors["factor"].to_numpy()[i:j + 1]
            out.append({"from_km": round(float(d[i]), 2), "to_km": round(float(d[j]), 2),
                        "slower_pct": float(np.exp(np.nanmean(np.log(f))) - 1) * 100,
                        "runs": int(np.nanmax(factors["runs"].to_numpy()[i:j + 1]))})
        i = j + 1
    return sorted(out, key=lambda r: -r["slower_pct"])


def coverage(factors: pd.DataFrame) -> float:
    return float(factors["factor"].notna().mean()) if len(factors) else 0.0
