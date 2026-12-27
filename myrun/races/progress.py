"""Progress over the race log: bests, repeated races, ranks, pacing and climb.

The analytics functions are pure: they take the frame of `store.table()`, read nothing else
and never fail on an empty log or a missing value (a missing number is NaN, a missing
result None). Only the text reports at the end read the log.
"""

from __future__ import annotations

import re

import pandas as pd

from myrun.config import Config
from myrun.dates import today_ts
from myrun.races import store, tools

# The "kilometre effort" rule: this many metres of climb cost as much as one flat kilometre.
CLIMB_M_PER_EFFORT_KM = 100
TRAIL_MIN_CLIMB_M = 150          # chosen: a road race with this much climb counts in `efforts`
SERIES_DISTANCE_TOLERANCE = 0.15     # editions of one race differ at most this much in distance
SAME_COURSE_TOLERANCE = 0.03         # within this, two editions are compared by time, else by pace
STAGE_GAP_DAYS = 14                  # same name this close together: stages of one event, not editions
# Words that come and go between years in a race name ("Sant Silvestre del Masnou").
_NAME_FILLERS = frozenset("de del dels la el les els d l the of".split())
HALFWAY_MAT_TOLERANCE = 0.05     # chosen: a mat this close to halfway (share of the distance) gives halves
MIN_FADE_SEGMENT_KM = 2.0        # chosen: shorter segments do not count in the fade
EVEN_SPLIT_PCT = 1.0             # halves within this share of the first half are "even"
FINISH_SLACK_KM = 0.1            # a split this close to the finish is the finish
MAX_START_LOSS_S = 30 * 60       # a longer gap between gun and net time is a typing error
DISTANCE_WORDS = {"5k": "5 km", "10k": "10 km", "half": "Half marathon", "marathon": "Marathon"}

_NAN = float("nan")
_TEXT = ("id", "name", "status", "type", "splits")
_NUMBERS = ("distance_km", "elevation_m", "official_time_s", "gun_time_s",
            "rank_pct", "rank_gender_pct", "rank_category_pct")
_PCT = {"rank_pct": "top_all_pct", "rank_gender_pct": "top_gender_pct",
        "rank_category_pct": "top_category_pct"}

PER_DISTANCE_COLUMNS = ["distance", "date", "id", "name", "time_s", "pace_s_per_km",
                        "best_before_s", "is_best", "gap_to_best_s", "gap_to_best_pct",
                        "gap_to_then_s"]
EDITION_COLUMNS = ["series", "name", "date", "id", "distance_km", "time_s", "pace_s_per_km", "rank_pct",
                   "change_s", "change_pct", "is_best_edition"]
PERCENTILE_COLUMNS = ["date", "id", "name", "type", "distance_km", *_PCT.values()]
YEARLY_PERCENTILE_COLUMNS = ["year", *_PCT.values(), "races"]
BEST_COLUMNS = ["distance", "time_s", "date", "id", "name", "races", "current_year_s",
                "previous_year_s"]
SEASON_COLUMNS = ["year", "races", "km", "road", "trail", "bests", "median_rank_pct"]
EFFORT_COLUMNS = ["date", "name", "id", "km", "climb_m", "climb_per_km", "time_s",
                  "pace_s_per_km", "effort_km", "effort_pace_s_per_km"]
START_LOSS_COLUMNS = ["date", "id", "name", "gun_time_s", "official_time_s", "loss_s"]


def _number(value) -> float:
    number = pd.to_numeric(value, errors="coerce")
    return _NAN if pd.isna(number) else float(number)


def _ratio(top, bottom) -> float:
    return top / bottom if pd.notna(top) and pd.notna(bottom) and bottom > 0 else _NAN


def _done(races: pd.DataFrame | None) -> pd.DataFrame:
    """The races that were run, oldest first, with every column this module reads."""
    frame = pd.DataFrame() if races is None else races.copy()
    for column in _TEXT:
        if column not in frame:
            frame[column] = None
    for column in _NUMBERS:
        frame[column] = (pd.to_numeric(frame[column], errors="coerce").astype("float64")
                         if column in frame else _NAN)
    frame["date"] = pd.to_datetime(frame["date"] if "date" in frame else None, errors="coerce")
    frame["name"] = frame["name"].fillna("").astype(str).str.strip()
    frame = frame[(frame["status"] == "done") & frame["date"].notna()]
    return frame.sort_values(["date", "id"]).reset_index(drop=True)


def _frame(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=columns)
    if "date" in columns:
        out["date"] = pd.to_datetime(out["date"])
    return out


# ---- standard distances -------------------------------------------------------------------

def distance_key(km, kind) -> str | None:
    """The standard road distance ("10 km") a race counts for, or None."""
    km = _number(km)
    if kind != "road" or pd.isna(km):
        return None
    for label, standard, tolerance in tools.BEST_DISTANCES:
        if abs(km - standard) <= tolerance:
            return label
    return None


def per_distance(races: pd.DataFrame) -> pd.DataFrame:
    """Every timed road race at a standard distance against the bests at that distance, by
    distance and date. `gap_to_then_s` is negative for an improvement. The first race at a
    distance is a best (it has no `best_before_s`); an equalled time is not."""
    done = _done(races)
    done["distance"] = [distance_key(km, kind) for km, kind in zip(done["distance_km"], done["type"])]
    done = done[done["distance"].notna() & (done["official_time_s"] > 0)]
    rows = []
    for label, _, _ in tools.BEST_DISTANCES:
        group = done[done["distance"] == label]
        best, so_far = group["official_time_s"].min(), _NAN
        for race in group.to_dict("records"):
            time_s = race["official_time_s"]
            rows.append({"distance": label, "date": race["date"], "id": race["id"],
                         "name": race["name"], "time_s": time_s,
                         "pace_s_per_km": _ratio(time_s, race["distance_km"]),
                         "best_before_s": so_far,
                         "is_best": bool(pd.isna(so_far) or time_s < so_far),
                         "gap_to_best_s": time_s - best,
                         "gap_to_best_pct": (time_s - best) / best * 100,
                         "gap_to_then_s": time_s - so_far})
            so_far = time_s if pd.isna(so_far) else min(so_far, time_s)
    return _frame(rows, PER_DISTANCE_COLUMNS)


def bests(races: pd.DataFrame, today=None) -> pd.DataFrame:
    """The best per standard distance, with the best of this and of last calendar year."""
    history = per_distance(races)
    year = today_ts(today).year
    rows = []
    for label, _, _ in tools.BEST_DISTANCES:
        group = history[history["distance"] == label]
        if group.empty:
            continue
        best = group.loc[group["time_s"].idxmin()]
        years = group["date"].dt.year
        rows.append({"distance": label, "time_s": best["time_s"], "date": best["date"],
                     "id": best["id"], "name": best["name"], "races": len(group),
                     "current_year_s": float(group[years == year]["time_s"].min()),
                     "previous_year_s": float(group[years == year - 1]["time_s"].min())})
    return _frame(rows, BEST_COLUMNS)


def seasons(races: pd.DataFrame) -> pd.DataFrame:
    """One row per year: races run, km, road and trail counts, bests set, median rank."""
    done = _done(races)
    history = per_distance(races)
    set_in = history[history["is_best"].astype(bool)]["date"].dt.year
    rows = []
    for year, group in done.groupby(done["date"].dt.year):
        ranks = group["rank_pct"].where(group["rank_pct"] > 0)
        rows.append({"year": int(year), "races": len(group), "km": float(group["distance_km"].sum()),
                     "road": int((group["type"] == "road").sum()),
                     "trail": int((group["type"] == "trail").sum()),
                     "bests": int((set_in == year).sum()), "median_rank_pct": float(ranks.median())})
    return _frame(rows, SEASON_COLUMNS)


# ---- repeated races -----------------------------------------------------------------------

_DISTANCE_IN_NAME = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:km|k|m)\b")
_NUMBER_WORD = re.compile(r"\d+(?:st|nd|rd|th|a|e|o|r|er|n|t|na|ra|on|ma|va|ena|ava|eme)?")
_ROMAN = re.compile(r"(?=[ivxlc])c{0,3}(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")


def _series_name(name: str) -> str:
    words = store._fold(_DISTANCE_IN_NAME.sub(" ", str(name).lower())).split()
    kept = []
    for position, word in enumerate(words):
        # A Roman numeral is an edition number when it leads the name or is long; a short
        # one further on ("vi", "xl", "mil") is more often a word.
        numeral = _ROMAN.fullmatch(word) and (position == 0 or len(word) >= 3)
        if not (word in _NAME_FILLERS or _NUMBER_WORD.fullmatch(word) or numeral):
            kept.append(word)
    return " ".join(kept)


def _series_groups(done: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """(series key, its races) for every race run twice or more. One name with several
    distances gives a series per distance, with the distance in the key; an edition without
    a distance joins when the name has one distance only. Races of one name within a few
    days of each other are stages of one event, not editions: those are left out."""
    keys = done["name"].map(_series_name)
    groups = []
    for key, group in done.groupby(keys):
        if not key:
            continue
        clusters: list[list] = []
        known = group[group["distance_km"] > 0].sort_values("distance_km", kind="stable")
        for index, km in known["distance_km"].items():
            if clusters and km <= done.at[clusters[-1][0], "distance_km"] * (1 + SERIES_DISTANCE_TOLERANCE):
                clusters[-1].append(index)
            else:
                clusters.append([index])
        if len(clusters) == 1:
            clusters[0] += [i for i in group.index if i not in known.index]
        for cluster in clusters:
            rows = done.loc[sorted(cluster)].sort_values("date", kind="stable")
            days = rows["date"].diff().dt.days
            stage = (days <= STAGE_GAP_DAYS) | (days.shift(-1) <= STAGE_GAP_DAYS)
            rows = rows[~stage.fillna(False)]
            if len(rows) < 2:
                continue
            suffix = f" ({rows['distance_km'].median():g} km)" if len(clusters) > 1 else ""
            groups.append((key + suffix, rows))
    return groups


def editions(races: pd.DataFrame) -> pd.DataFrame:
    """The races run more than once, one row per edition, by series and date.

    When every edition ran the same distance (or none is stated), editions are compared by
    time: `change_s` against the timed edition before (negative is faster), and the best
    edition is the fastest time. When the course length changed over the years they are
    compared by pace: `change_pct`, and the best edition is the fastest pace. `change_s` is
    then only given between two editions of the same length."""
    rows = []
    for key, group in _series_groups(_done(races)):
        name = group["name"].iloc[-1]
        paces = group["official_time_s"] / group["distance_km"].where(group["distance_km"] > 0)
        by_time = _same_course(group["distance_km"])
        measure = group["official_time_s"] if by_time else paces
        best, before = measure.min(), None
        for race, pace, value in zip(group.to_dict("records"), paces, measure):
            time_s, km = race["official_time_s"], race["distance_km"]
            row = {"series": key, "name": name, "date": race["date"], "id": race["id"],
                   "distance_km": km, "time_s": time_s, "pace_s_per_km": pace,
                   "rank_pct": race["rank_pct"], "change_s": _NAN, "change_pct": _NAN,
                   "is_best_edition": bool(pd.notna(value) and value == best)}
            if before is not None and pd.notna(time_s):
                row["change_pct"] = _ratio(pace - before[1], before[1]) * 100
                if by_time or abs(km - before[2]) <= SAME_COURSE_TOLERANCE * before[2]:
                    row["change_s"] = time_s - before[0]
            if pd.notna(time_s):
                before = (time_s, pace, km)
            rows.append(row)
    return _frame(rows, EDITION_COLUMNS)


def _same_course(distances: pd.Series) -> bool:
    """Whether editions can be compared by time: their stated distances barely differ."""
    known = distances[distances > 0]
    return known.empty or known.max() - known.min() <= SAME_COURSE_TOLERANCE * known.min()


def series_of(races: pd.DataFrame, race_id) -> pd.DataFrame:
    """The editions of the series a race belongs to (empty when it was run once)."""
    every = editions(races)
    keys = every.loc[every["id"] == race_id, "series"]
    if keys.empty:
        return every.iloc[0:0]
    return every[every["series"] == keys.iloc[0]].reset_index(drop=True)


# ---- ranks --------------------------------------------------------------------------------

def percentiles(races: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per race, per year): the "top x %" overall, in the gender and in the category, and
    their yearly medians. `races` counts the races with at least one of them."""
    done = _done(races)
    for source, target in _PCT.items():
        done[target] = done[source].where((done[source] > 0) & (done[source] <= 100))
    ranked = done.dropna(subset=list(_PCT.values()), how="all")
    each = ranked[PERCENTILE_COLUMNS].reset_index(drop=True)
    rows = [{"year": int(year), **{c: float(group[c].median()) for c in _PCT.values()},
             "races": len(group)}
            for year, group in ranked.groupby(ranked["date"].dt.year)]
    return each, _frame(rows, YEARLY_PERCENTILE_COLUMNS)


# ---- pacing -------------------------------------------------------------------------------

_SPLIT = re.compile(
    r"(?<![\w.:])(?:(?P<number>\d+(?:[.,]\d+)?)\s*(?P<unit>km|k|m)|k\s*(?P<kth>\d+(?:[.,]\d+)?)"
    r"|(?P<half>half|mitja))\s*[:=]?\s*(?P<time>\d{1,3}(?::\d{2}){1,2})(?![\d:])",
    re.IGNORECASE)


def parse_splits(text, distance_km=None, official_s=None) -> list[dict]:
    """"5k 0:22:47, 10k 0:46:34" -> segments {from_km, to_km, seconds, pace_s_per_km}. With
    the official time and distance the last segment runs to the finish. Labels "5k", "k5",
    "10000m" and "half"; what does not parse, or does not go up, is dropped."""
    distance, official = _number(distance_km), _number(official_s)
    finished = distance > 0 and official > 0
    points = []
    for match in _SPLIT.finditer(text if isinstance(text, str) else ""):
        if match["half"]:
            km = 42.195 / 2
        else:
            km = float((match["number"] or match["kth"]).replace(",", "."))
            if (match["unit"] or "").lower() == "m":
                km /= 1000
        try:
            seconds = store.parse_duration(match["time"])
        except store.RaceLogError:
            continue
        if km > 0 and seconds:
            points.append((km, seconds))
    segments, last_km, last_s = [], 0.0, 0.0
    points.sort(key=lambda p: p[0])
    if finished:
        points = [(km, s) for km, s in points if km < distance - FINISH_SLACK_KM and s < official]
        points.append((distance, official))
    for km, seconds in points:
        if km > last_km and seconds > last_s:
            segments.append({"from_km": last_km, "to_km": km, "seconds": seconds - last_s,
                             "pace_s_per_km": (seconds - last_s) / (km - last_km)})
            last_km, last_s = km, seconds
    return segments


def pacing(race) -> dict | None:
    """How a race was paced, from its splits: the segments, both halves (interpolated inside
    the segment with the midpoint), the fade and a verdict "even", "negative" (faster second
    half) or "positive". None without an official time, a distance and two segments.

    The halves and the verdict are None when no timing mat stood near halfway: a single mat
    at 7 km of 10 says too little about the halves, and such mats are often not where
    their label says."""
    distance, official = _number(race.get("distance_km")), _number(race.get("official_time_s"))
    if not (distance > 0 and official > 0):
        return None
    segments = parse_splits(race.get("splits"), distance, official)
    if len(segments) < 2:
        return None
    half = distance / 2
    # A short last stretch (the final kilometre of a half marathon) is a sprint, not pacing.
    long = [s for s in segments if s["to_km"] - s["from_km"] >= MIN_FADE_SEGMENT_KM]
    paces = [s["pace_s_per_km"] for s in (long if len(long) >= 2 else segments)]
    fade = (max(paces) / min(paces) - 1) * 100
    if not any(abs(s["to_km"] - half) <= HALFWAY_MAT_TOLERANCE * distance for s in segments[:-1]):
        return {"segments": segments, "first_half_s": None, "second_half_s": None,
                "split_diff_s": None, "fade_pct": fade, "verdict": None}
    first = 0.0
    for segment in segments:
        covered = min(segment["to_km"], half) - segment["from_km"]
        if covered > 0:
            first += covered * segment["pace_s_per_km"]
    second = official - first
    diff = second - first
    if abs(diff) <= first * EVEN_SPLIT_PCT / 100:
        verdict = "even"
    else:
        verdict = "negative" if diff < 0 else "positive"
    return {"segments": segments, "first_half_s": first, "second_half_s": second,
            "split_diff_s": diff, "fade_pct": fade, "verdict": verdict}


# ---- climb and start ----------------------------------------------------------------------

def effort(race) -> dict | None:
    """The flat equivalent of a race with climb: {effort_km, climb_per_km,
    effort_pace_s_per_km (NaN without an official time)}. None without climb or distance."""
    km, climb = _number(race.get("distance_km")), _number(race.get("elevation_m"))
    if not (km > 0 and climb > 0):
        return None
    effort_km = km + climb / CLIMB_M_PER_EFFORT_KM
    return {"effort_km": effort_km, "climb_per_km": climb / km,
            "effort_pace_s_per_km": _ratio(_number(race.get("official_time_s")), effort_km)}


def efforts(races: pd.DataFrame) -> pd.DataFrame:
    """The trail races and the races with much climb, by date. A value that needs a missing
    one is NaN."""
    done = _done(races)
    done = done[(done["elevation_m"] >= TRAIL_MIN_CLIMB_M) | (done["type"] == "trail")]
    rows = []
    for race in done.to_dict("records"):
        km, climb, time_s = race["distance_km"], race["elevation_m"], race["official_time_s"]
        effort_km = km + climb / CLIMB_M_PER_EFFORT_KM if km > 0 else _NAN
        rows.append({"date": race["date"], "name": race["name"], "id": race["id"], "km": km,
                     "climb_m": climb, "climb_per_km": _ratio(climb, km), "time_s": time_s,
                     "pace_s_per_km": _ratio(time_s, km), "effort_km": effort_km,
                     "effort_pace_s_per_km": _ratio(time_s, effort_km)})
    return _frame(rows, EFFORT_COLUMNS)


def start_loss(races: pd.DataFrame) -> pd.DataFrame:
    """Seconds between the gun and the start line (gun time minus net time), by date."""
    done = _done(races)
    done["loss_s"] = done["gun_time_s"] - done["official_time_s"]
    done = done[(done["loss_s"] >= 0) & (done["loss_s"] <= MAX_START_LOSS_S)]
    return done[START_LOSS_COLUMNS].reset_index(drop=True)


# ---- text ---------------------------------------------------------------------------------

def _gap(seconds) -> str:
    """'18 s' or '1:35', without a sign."""
    total = int(round(abs(float(seconds))))
    return f"{total} s" if total < 60 else tools.clock(total)


def _change(seconds) -> str:
    if pd.isna(seconds):
        return ""
    if not round(seconds):
        return "same time"
    return f"{_gap(seconds)} {'faster' if seconds < 0 else 'slower'}"


def _pace(seconds_per_km) -> str:
    return tools.pace(seconds_per_km, 1)


def _top(row) -> str:
    parts = [f"{label} top {row[column]:.1f} %" for column, label in
             (("top_all_pct", "overall"), ("top_gender_pct", "gender"),
              ("top_category_pct", "category")) if pd.notna(row[column])]
    return ", ".join(parts)


def _edition_line(row) -> str:
    text = f"{row['date']:%Y-%m-%d}  {tools.clock(row['time_s'])}  {_pace(row['pace_s_per_km'])}"
    if pd.notna(row["rank_pct"]):
        text += f"  top {row['rank_pct']:.1f} %"
    if pd.notna(row["change_s"]):
        text += f"  {_change(row['change_s'])}"
    elif pd.notna(row["change_pct"]):
        text += (f"  {row['distance_km']:g} km, {abs(row['change_pct']):.1f} % "
                 f"{'faster' if row['change_pct'] < 0 else 'slower'} per km")
    return text + ("  (fastest)" if row["is_best_edition"] else "")


def _effort_line(row) -> str:
    climb = "climb n/a" if pd.isna(row["climb_m"]) else f"{row['climb_m']:.0f} m+"
    km = "n/a" if pd.isna(row["km"]) else f"{row['km']:g} km"
    return (f"{row['date']:%Y-%m-%d}  {row['name']}: {km}, {climb}, {tools.clock(row['time_s'])}, "
            f"{_pace(row['pace_s_per_km'])}, effort {_pace(row['effort_pace_s_per_km'])}")


def report_text(cfg: Config, distance: str = "", today=None) -> str:
    """The progress report. With a `distance` ("5k", "10k", "half" or "marathon"), only the
    best and the whole history at that distance."""
    wanted = str(distance or "").strip().lower()
    if wanted and wanted not in DISTANCE_WORDS:
        raise store.RaceLogError(f"distance must be one of {', '.join(DISTANCE_WORDS)}")
    races = store.table(cfg)
    if _done(races).empty:
        return "No races run yet."
    best, history = bests(races, today), per_distance(races)
    if wanted:
        best = best[best["distance"] == DISTANCE_WORDS[wanted]]
        history = history[history["distance"] == DISTANCE_WORDS[wanted]]
        if history.empty:
            return f"No road race at {DISTANCE_WORDS[wanted].lower()} with an official time yet."
    lines = []
    if len(best):
        lines.append("Bests (official time, road):")
        for row in best.to_dict("records"):
            text = (f"  {row['distance']}: {tools.clock(row['time_s'])} ({row['name']}, "
                    f"{row['date']:%Y-%m-%d}), {row['races']} race(s)")
            for column, label in (("current_year_s", "this year"), ("previous_year_s", "last year")):
                if pd.notna(row[column]):
                    text += f", {label} {tools.clock(row[column])}"
            lines.append(text)
    for label, group in history.groupby("distance", sort=False):
        lines.append(f"\n{label}, oldest first:")
        for row in (group if wanted else group.tail(8)).to_dict("records"):
            mark = ("" if not row["is_best"] else "  first at the distance"
                    if pd.isna(row["best_before_s"]) else "  new best")
            gap = f"  +{_gap(row['gap_to_best_s'])} on best" if row["gap_to_best_s"] >= 0.5 else ""
            lines.append(f"  {row['date']:%Y-%m-%d}  {tools.clock(row['time_s'])}  "
                         f"{_pace(row['pace_s_per_km'])}  {row['name']}{mark}{gap}")
    if wanted:
        return "\n".join(lines)
    repeated = editions(races)
    if len(repeated):
        lines.append("\nRepeated races:")
        for _, group in repeated.groupby("series", sort=False):
            lines.append(f"  {group['name'].iloc[0]} ({len(group)} editions)")
            lines += [f"    {_edition_line(row)}" for row in group.to_dict("records")]
    lines.append("\nSeasons:")
    for row in seasons(races).to_dict("records"):
        text = (f"  {row['year']}: {row['races']} race(s), {row['km']:.0f} km, {row['road']} road, "
                f"{row['trail']} trail, {row['bests']} new best(s)")
        if pd.notna(row["median_rank_pct"]):
            text += f", median top {row['median_rank_pct']:.1f} %"
        lines.append(text)
    climbs = efforts(races)
    if len(climbs):
        lines.append("\nTrail and climb, last 8 (effort pace counts 100 m of climb as 1 km):")
        lines += [f"  {_effort_line(row)}" for row in climbs.tail(8).to_dict("records")]
    loss = start_loss(races)
    if len(loss):
        lines.append(f"\nStart line: {_gap(loss['loss_s'].mean())} after the gun on average, "
                     f"{len(loss)} race(s).")
    return "\n".join(lines).strip()


def race_text(cfg: Config, ref: str) -> str:
    """One race against the rest of the log."""
    found = store.find(cfg, ref)
    races = store.table(cfg)
    row = races[races["id"] == found["id"]].iloc[0].to_dict()
    lines = [f"[{int(row['id'])}] {row['date']:%Y-%m-%d} {str(row['name']).strip()}"]
    if row["status"] != "done":
        return "\n".join([*lines, f"Not run (status {row['status']})."])
    time_s, km = row["official_time_s"], row["distance_km"]
    if pd.notna(time_s):
        lines.append(f"Time: {tools.clock(time_s)} official, {tools.pace(time_s, km)}")
    elif pd.notna(row["watch_time_s"]):
        lines.append(f"Time: {tools.clock(row['watch_time_s'])} on the watch (no official time), "
                     f"{tools.pace(row['watch_time_s'], km)}")
    else:
        lines.append("Time: none in the log")
    ranks = percentiles(races)[0]
    ranks = ranks[ranks["id"] == row["id"]]
    if len(ranks):
        lines.append(f"Rank: {_top(ranks.iloc[0])}")
    history = per_distance(races)
    mine = history[history["id"] == row["id"]]
    if len(mine):
        here = mine.iloc[0]
        group = history[history["distance"] == here["distance"]]
        place = int((group["time_s"] < here["time_s"]).sum()) + 1
        lines.append(f"At {here['distance'].lower()}: number {place} of {len(group)} by time")
        if pd.isna(here["best_before_s"]):
            lines.append("  First race at this distance.")
        else:
            lines.append(f"  Against the best before it: {_change(here['gap_to_then_s'])}"
                         + (" (new best)" if here["is_best"] else ""))
        now = here["gap_to_best_s"]
        lines.append("  It is the best today." if now < 0.5 else
                     f"  Against the best today: {_gap(now)} slower ({here['gap_to_best_pct']:.1f} %)")
    series = series_of(races, row["id"])
    earlier = series[series["date"] < row["date"]]
    if len(earlier):
        lines.append("Earlier editions:")
        for edition in earlier.to_dict("records"):
            versus = ""
            if pd.notna(edition["time_s"]) and pd.notna(time_s) and km:
                if abs(km - edition["distance_km"]) <= SAME_COURSE_TOLERANCE * edition["distance_km"]:
                    versus = f"  this one {_change(time_s - edition['time_s'])}"
                else:
                    gap = time_s / km - edition["pace_s_per_km"]
                    versus = (f"  {edition['distance_km']:g} km, {_pace(edition['pace_s_per_km'])}"
                              f"  this one {_change(gap)} per km")
            lines.append(f"  {edition['date']:%Y-%m-%d}  {tools.clock(edition['time_s'])}{versus}")
    pace_of = pacing(row)
    if pace_of:
        if pace_of["verdict"]:
            lines.append(f"Pacing: {pace_of['verdict']} split, halves "
                         f"{tools.clock(pace_of['first_half_s'])} and "
                         f"{tools.clock(pace_of['second_half_s'])}, fade {pace_of['fade_pct']:.1f} %")
        else:
            lines.append("Pacing (no timing mat near halfway, so no halves):")
        lines += [f"  {s['from_km']:g} to {s['to_km']:g} km: {tools.clock(s['seconds'])}, "
                  f"{_pace(s['pace_s_per_km'])}" for s in pace_of["segments"]]
    climb = effort(row)
    if climb:
        lines.append(f"Climb: {climb['climb_per_km']:.0f} m per km, effort distance "
                     f"{climb['effort_km']:.1f} km, effort pace {_pace(climb['effort_pace_s_per_km'])}")
    loss = start_loss(races)
    loss = loss[loss["id"] == row["id"]]
    if len(loss):
        lines.append(f"Start line: {_gap(loss['loss_s'].iloc[0])} after the gun")
    lines += _context_lines(cfg, races, row["id"])
    return "\n".join(lines)


def _context_lines(cfg: Config, races: pd.DataFrame, race_id) -> list[str]:
    """The expected time and the weather of one race (see `context`); nothing when the
    activities cannot be read."""
    from myrun.activities import activities
    from myrun.races import context
    lines = []
    expected = context.predictions(races)
    expected = expected[expected["id"] == race_id]
    if len(expected):
        lines.append("Expected: " + context.prediction_text(expected.iloc[0]))
    try:
        weather = context.conditions(races, activities(cfg=cfg))
    except Exception:           # no activity database: the race stands without its weather
        return lines
    weather = weather[weather["id"] == race_id]
    if len(weather):
        lines.append("Conditions: " + context.conditions_text(weather.iloc[0]))
    return lines


def _named(name: str, date: pd.Timestamp) -> str:
    return name if str(date.year) in name else f"{name} {date.year}"


def headline(cfg: Config, ref: str) -> str:
    """One line when the race is notable, else "": a new best at a standard distance on that
    day (not the first race at it), or the fastest of all editions of a repeated race."""
    race_id = store.find(cfg, ref)["id"]
    races = store.table(cfg)
    history = per_distance(races)
    mine = history[history["id"] == race_id]
    if len(mine) and pd.notna(mine["best_before_s"].iloc[0]) and round(mine["gap_to_then_s"].iloc[0]) < 0:
        here = mine.iloc[0]
        before = history[(history["distance"] == here["distance"])
                         & (history["time_s"] == here["best_before_s"])].iloc[0]
        return (f"New best at {here['distance'].lower()}: {tools.clock(here['time_s'])}, "
                f"{_gap(here['gap_to_then_s'])} faster than {_named(before['name'], before['date'])}")
    series = series_of(races, race_id)
    series = series[series["time_s"].notna()]
    mine = series[series["id"] == race_id]
    others = series[series["id"] != race_id]
    if not (len(mine) and len(others)):
        return ""
    # The same measure as `editions`: time on an unchanged course, else pace.
    column = "time_s" if _same_course(series["distance_km"]) else "pace_s_per_km"
    here, rest = mine.iloc[0], others[others[column].notna()]
    if len(rest) and pd.notna(here[column]) and round(rest[column].min() - here[column]) > 0:
        second = rest.loc[rest[column].idxmin()]
        gain = _gap(second[column] - here[column]) + (" per km" if column == "pace_s_per_km" else "")
        return f"Fastest of {len(series)} editions, {gain} faster than {second['date']:%Y}"
    return ""
