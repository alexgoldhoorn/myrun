"""Elevation profile: smoothing, gradient, climb totals, sections and gradient bins.

Every function works on the resampled route (one row per fixed step). Thresholds are
constants at the top, each marked chosen (by Claude) or spec (from the route-analyzer spec);
tune them against races with a known official D+ (`python -m myrun.routes validate`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Spec: smooth over ~50-100 m. Chosen 80 m: wide enough to remove the 30 m DEM's pixel steps,
# narrow enough to keep a 100 m wall.
SMOOTH_WINDOW_M = 80.0
# Spec: 3-5 m. A rise or drop smaller than this is noise and does not count towards D+/D-.
HYSTERESIS_M = 3.0
# Spec: a climb starts when the gradient stays above ~3 % for >= 200 m, ends when it stays
# below for >= 100 m.
CLIMB_GRADE_PCT = 3.0
MIN_CLIMB_M = 200.0
MIN_BREAK_M = 100.0
# Spec: max gradient over a 100 m window, not a single step.
MAX_GRADE_WINDOW_M = 100.0
# Spec: gradient bins, separately for up and down.
GRADE_BINS = (0.0, 5.0, 10.0, 15.0, 25.0, np.inf)
BIN_LABELS = ("<5", "5-10", "10-15", "15-25", ">25")


def smooth(ele: np.ndarray, step_m: float, window_m: float = SMOOTH_WINDOW_M) -> np.ndarray:
    """Centred moving average over `window_m` metres (shorter at the ends); NaNs are bridged
    by interpolation first, so a short gap in the heights does not break the profile."""
    ele = np.asarray(ele, float)
    if np.isfinite(ele).sum() < 2:
        return np.full_like(ele, np.nan)
    idx = np.arange(len(ele))
    ok = np.isfinite(ele)
    filled = np.interp(idx, idx[ok], ele[ok])
    points = max(1, int(round(window_m / step_m)))
    if points % 2 == 0:
        points += 1
    return pd.Series(filled).rolling(points, center=True, min_periods=1).mean().to_numpy()


def grade_pct(ele: np.ndarray, step_m: float) -> np.ndarray:
    """Gradient (%) of each step i -> i+1; one shorter than `ele`."""
    return np.diff(ele) / step_m * 100.0


def climb_totals(ele: np.ndarray, threshold_m: float = HYSTERESIS_M) -> tuple[float, float]:
    """Total ascent and descent (m), counting a change only once it exceeds `threshold_m`
    from the last turning point, so noise does not add up."""
    ele = np.asarray(ele, float)
    ele = ele[np.isfinite(ele)]
    if len(ele) < 2:
        return float("nan"), float("nan")
    up = down = 0.0
    ref = ele[0]
    direction = 0                         # 1 climbing, -1 descending, 0 not yet known
    for h in ele[1:]:
        if direction >= 0:
            if h > ref:
                if direction == 1:
                    up += h - ref
                    ref = h
                elif h - ref >= threshold_m:
                    up += h - ref
                    ref, direction = h, 1
            elif ref - h >= threshold_m:
                down += ref - h
                ref, direction = h, -1
        else:
            if h < ref:
                down += ref - h
                ref = h
            elif h - ref >= threshold_m:
                up += h - ref
                ref, direction = h, 1
    return up, down


def _runs(labels: np.ndarray) -> list[list]:
    """Run-length encoding: [label, start, end_exclusive]."""
    runs: list[list] = []
    for i, lab in enumerate(labels):
        if runs and runs[-1][0] == lab:
            runs[-1][2] = i + 1
        else:
            runs.append([lab, i, i + 1])
    return runs


def _merge(runs: list[list]) -> list[list]:
    out: list[list] = []
    for run in runs:
        if out and out[-1][0] == run[0]:
            out[-1][2] = run[2]
        else:
            out.append(list(run))
    return out


def section_labels(grade: np.ndarray, step_m: float) -> np.ndarray:
    """Label each step 'climb', 'descent' or 'flat' with hysteresis: a climb or descent must
    last MIN_CLIMB_M, and a break shorter than MIN_BREAK_M inside one does not end it."""
    raw = np.where(grade > CLIMB_GRADE_PCT, "climb",
                   np.where(grade < -CLIMB_GRADE_PCT, "descent", "flat")).astype(object)
    runs = _runs(raw)
    # 1. A short interruption between two runs of the same direction joins them.
    changed = True
    while changed:
        changed = False
        for k in range(1, len(runs) - 1):
            prev, cur, nxt = runs[k - 1], runs[k], runs[k + 1]
            if (prev[0] == nxt[0] != "flat" and cur[0] != prev[0]
                    and (cur[2] - cur[1]) * step_m < MIN_BREAK_M):
                cur[0] = prev[0]
                changed = True
        runs = _merge(runs)
    # 2. A climb or descent shorter than MIN_CLIMB_M is rolling ground, not a section.
    for run in runs:
        if run[0] != "flat" and (run[2] - run[1]) * step_m < MIN_CLIMB_M:
            run[0] = "flat"
    runs = _merge(runs)
    # 3. A flat stretch shorter than MIN_BREAK_M is not a section of its own: it goes to the
    #    section before it (or after it, at the start).
    if len(runs) > 1:
        for k, run in enumerate(runs):
            if run[0] == "flat" and (run[2] - run[1]) * step_m < MIN_BREAK_M:
                run[0] = runs[k - 1][0] if k > 0 else runs[k + 1][0]
        runs = _merge(runs)
    labels = np.empty(len(grade), dtype=object)
    for lab, a, b in runs:
        labels[a:b] = lab
    return labels


def window_grade(ele: np.ndarray, step_m: float, window_m: float = MAX_GRADE_WINDOW_M) -> np.ndarray:
    """Gradient (%) over each `window_m` stretch starting at every point (empty if the route
    is shorter than the window)."""
    n = max(1, int(round(window_m / step_m)))
    if len(ele) <= n:
        return np.array([(ele[-1] - ele[0]) / max(step_m * (len(ele) - 1), step_m) * 100])
    return (ele[n:] - ele[:-n]) / (n * step_m) * 100.0


def centred_grade(ele: np.ndarray, step_m: float, window_m: float = MAX_GRADE_WINDOW_M) -> np.ndarray:
    """Gradient (%) over the `window_m` centred on each point, one value per point (the
    edges take the nearest full window)."""
    wg = window_grade(ele, step_m, window_m)
    pad = len(ele) - len(wg)
    return np.pad(wg, (pad // 2, pad - pad // 2), mode="edge")[:len(ele)]


def bin_shares(grade: np.ndarray, step_m: float) -> dict[str, float]:
    """Distance (km) in each gradient bin, separately up ('up <5', ...) and down ('down <5', ...).
    A step with zero gradient counts as up <5."""
    out: dict[str, float] = {}
    up = grade >= 0
    for direction, mask in (("up", up), ("down", ~up)):
        counts, _ = np.histogram(np.abs(grade[mask]), bins=GRADE_BINS)
        for label, count in zip(BIN_LABELS, counts):
            out[f"{direction} {label}"] = count * step_m / 1000.0
    return out


def sections(points: pd.DataFrame, step_m: float) -> pd.DataFrame:
    """Climbs, descents and flat/rolling stretches with their numbers. `points` needs
    `dist_m` and `ele` (smoothed heights)."""
    ele = points["ele"].to_numpy()
    grade = grade_pct(ele, step_m)
    labels = section_labels(grade, step_m)
    rows = []
    for lab, a, b in _runs(labels):
        seg = ele[a:b + 1]                       # steps a..b-1 span points a..b
        length = (b - a) * step_m
        g = grade[a:b]
        wg = window_grade(seg, step_m)
        diffs = np.diff(seg)
        row = {
            "type": lab,
            "from_km": points["dist_m"].iat[a] / 1000.0,
            "to_km": points["dist_m"].iat[b] / 1000.0,
            "length_km": length / 1000.0,
            "d_plus_m": float(diffs[diffs > 0].sum()),
            "d_minus_m": float(-diffs[diffs < 0].sum()),
            "avg_grade_pct": float((seg[-1] - seg[0]) / length * 100.0),
            "max_up_pct": float(max(wg.max(), 0.0)),
            "max_down_pct": float(min(wg.min(), 0.0)),
            "ele_from_m": float(seg[0]),
            "ele_to_m": float(seg[-1]),
        }
        row.update(bin_shares(g, step_m))
        rows.append(row)
    return pd.DataFrame(rows)
