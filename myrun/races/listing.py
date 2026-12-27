"""The data behind the race list on the Races page: filters, personal bests, colour bands.

`frame` keeps every column numeric, so the table sorts by value; `styled` only changes how
the values are shown."""

from __future__ import annotations

import pandas as pd

from myrun.races import progress, store
from myrun.races import tools as race_tools
from myrun.ui import theme

# The road distances of tools.BEST_DISTANCES under the short names of the filter.
_SHORT = {"Half marathon": "Half"}
OTHER = "Other"
DISTANCE_GROUPS = (*(_SHORT.get(label, label) for label, _, _ in race_tools.BEST_DISTANCES), OTHER)
STATUS_FILTERS = ("All", "Run", "Planned")
PCT_BANDS = (10, 25, 50)                        # upper bounds of bands 1, 2 and 3 (top %)
PCT_COLUMNS = ("rank_pct", "rank_gender_pct", "rank_category_pct")
# The columns of the table, in order; `frame` holds more, which only shape the display.
# Time and rank come early: on a phone only the first columns show without scrolling.
COLUMNS = ("date", "name", "distance_km", "time_s", "pace_s", "rank", *PCT_COLUMNS, "type",
           "elevation_m", "diploma")
# Streamlit draws an empty cell for a missing value whatever the Styler says, so a race not run
# carries this number of seconds, shown as its status; it sorts after every real time.
NOT_RUN = 1e9
# The same for a race without a rank: sorting best first must not start with the empty ones.
NO_RANK = 1e9
TINTED_TYPES = ("trail", "mixed")
_STATUS_TEXT = {"planned": "planned", "dnf": "DNF", "dns": "DNS"}


def distance_group(km) -> str:
    """'5 km', '10 km', 'Half', 'Marathon' or 'Other' (also for a distance not known)."""
    if not store.is_empty(km):
        for label, target, tolerance in race_tools.BEST_DISTANCES:
            if abs(km - target) <= tolerance:
                return _SHORT.get(label, label)
    return OTHER


def narrow(races: pd.DataFrame, types=(), groups=(), status: str | None = "All") -> pd.DataFrame:
    """The races of the chosen types, distance groups and status; an empty choice keeps all.

    "Run" is every race started (done or did not finish)."""
    keep = pd.Series(True, index=races.index)
    if types:
        keep &= races["type"].isin(types)
    if groups:
        keep &= races["distance_km"].map(distance_group).isin(groups)
    if status == "Run":
        keep &= races["status"].isin(["done", "dnf"])
    elif status == "Planned":
        keep &= races["status"] == "planned"
    return races[keep]


def pb_ids(races: pd.DataFrame) -> set[int]:
    """Ids of the races that were a personal best at a standard distance on their day: road,
    finished, with an official time faster than every earlier one at that distance; the
    first race at a distance counts. One rule for the whole page: `progress.per_distance`."""
    history = progress.per_distance(races)
    return {int(i) for i in history.loc[history["is_best"].astype(bool), "id"]}


def frame(shown: pd.DataFrame, bests: set[int]) -> pd.DataFrame:
    """One row per race of `shown` (rows of store.table), in the same order and numbered from
    0. Times and pace are seconds. `time_s` is the official time, else the watch time
    (`watch` is then True), and empty for a race not finished."""
    races = shown.reset_index(drop=True)
    official = races["official_time_s"]
    finished = races["status"] == "done"
    out = pd.DataFrame({
        "date": races["date"],
        "name": races["name"].fillna("").str.strip(),
        "type": races["type"].fillna(""),
        "distance_km": races["distance_km"],
        "elevation_m": races["elevation_m"],
        "time_s": official.fillna(races["watch_time_s"]).where(finished),
        "pace_s": (official / races["distance_km"]).where(finished & (races["distance_km"] > 0)),
        "rank": races["rank_all"],
        **{column: races[column] for column in PCT_COLUMNS},
        "diploma": races["diploma"].fillna("") != "",
        "status": races["status"],
        "total": races["total_all"],
    })
    out["watch"] = official.isna() & out["time_s"].notna()
    out["pb"] = races["id"].isin(bests)
    return out


def pct_band(pct) -> int | None:
    """1 (top 10 %), 2 (top 25 %), 3 (top 50 %) or 4 (the rest); None without a rank."""
    if store.is_empty(pct):
        return None
    return next((band for band, edge in enumerate(PCT_BANDS, start=1) if pct <= edge),
                len(PCT_BANDS) + 1)


def _colour(name: str, dark: bool) -> str:
    return theme.COLOURS[name][1 if dark else 0]


def _background(name: str, dark: bool) -> str:
    return f"background-color: {_colour(name, dark)}"


def styled(listing: pd.DataFrame, dark: bool):
    """The table of `frame` as a pandas Styler: the same numbers, shown as times, ranks and
    percentages, with the colour coding of the legend."""
    shown = listing[list(COLUMNS)].copy()
    shown.loc[listing["status"] != "done", "time_s"] = NOT_RUN
    shown.loc[shown["elevation_m"] == 0, "elevation_m"] = float("nan")     # no climb: blank
    for column in PCT_COLUMNS:
        shown[column] = shown[column].fillna(NO_RANK)
    style = shown.style
    style.format(na_rep="")
    style.format("{:%d %b %y}", subset=["date"], na_rep="")
    style.format("{:.1f}", subset=["distance_km"], na_rep="")
    style.format(lambda v: "" if v >= NO_RANK else f"{v:.1f}", subset=list(PCT_COLUMNS))
    style.format("{:.0f}", subset=["elevation_m"], na_rep="")
    style.format(race_tools.clock, subset=["pace_s"], na_rep="")

    for index, race in listing.iterrows():
        def only(column, index=index):
            return pd.IndexSlice[[index], [column]]

        if race["status"] != "done":
            text = _STATUS_TEXT.get(race["status"], race["status"])
            style.format(lambda _, text=text: text, subset=only("time_s"))
        else:
            before, after = "PB " if race["pb"] else "", " (watch)" if race["watch"] else ""
            style.format(lambda v, b=before, a=after: f"{b}{race_tools.clock(v)}{a}",
                         subset=only("time_s"), na_rep="")
        of = "" if store.is_empty(race["total"]) else f" / {int(race['total'])}"
        style.format(lambda v, of=of: f"{int(v)}{of}", subset=only("rank"), na_rep="")

    def paint(data: pd.DataFrame) -> pd.DataFrame:
        css = pd.DataFrame("", index=data.index, columns=data.columns)
        planned = listing["status"] == "planned"
        css.loc[planned, :] = f"color: {_colour('muted', dark)}"
        for index, race in listing.iterrows():
            if race["type"] in TINTED_TYPES:        # road is the usual case: left plain
                css.loc[index, "type"] += f"; {_background('type-' + race['type'], dark)}"
            if race["pb"]:
                css.loc[index, "time_s"] = _background("pb", dark)
            for column in PCT_COLUMNS:
                band = pct_band(race[column])
                if band in (1, 2, 3):
                    css.loc[index, column] = _background(f"band{band}", dark)
        return css

    return style.apply(paint, axis=None)
