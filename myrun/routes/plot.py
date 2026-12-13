"""Static elevation profile (PNG), coloured by gradient bin, for notes and chat."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from myrun.routes.profile import BIN_LABELS, GRADE_BINS, grade_pct

# Chosen (by Claude): climbs warm (yellow to dark red), descents cool (light to dark blue),
# both getting darker with steepness, so the profile reads without a legend once learned.
UP_COLOURS = ("#e8e4d8", "#f4c542", "#f08c2e", "#d9452b", "#7f1d1d")
DOWN_COLOURS = ("#e8e4d8", "#9ecae1", "#4292c6", "#2166ac", "#08306b")
COLOUR_WINDOW_M = 50.0   # chosen (by Claude)
# Chosen (by Claude): trail-type strip under the profile, from smooth (grey) to rough (brown);
# unknown is a pale grey that no class uses.
TYPE_COLOURS = {"road": "#6b6b6b", "paved path": "#a9a9a9", "track": "#c8a165",
                "singletrack": "#7a9a3a", "technical singletrack": "#8b3a1a", "steps": "#5b2c83",
                "unknown": "#ececec"}


def profile_png(points: pd.DataFrame, sections: pd.DataFrame, step_m: float, path: Path,
                title: str, note: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    km = points["dist_m"].to_numpy() / 1000.0
    ele = points["ele"].to_numpy()
    # Colour by the gradient over COLOUR_WINDOW_M, so the fill shows the slope a runner feels
    # rather than 10 m stripes.
    grade = pd.Series(grade_pct(ele, step_m)).rolling(
        max(1, int(round(COLOUR_WINDOW_M / step_m))), center=True, min_periods=1).mean().to_numpy()
    bins = np.digitize(np.abs(grade), GRADE_BINS[1:-1])
    base = np.nanmin(ele) - max(10.0, 0.05 * (np.nanmax(ele) - np.nanmin(ele)))

    strip = "trail_type" in points
    if strip:
        fig, (ax, sx) = plt.subplots(2, 1, figsize=(12, 5.3), dpi=120, sharex=True,
                                     gridspec_kw={"height_ratios": [10, 1], "hspace": 0.05})
    else:
        fig, ax = plt.subplots(figsize=(12, 4.2), dpi=120)
    # One filled patch per run of steps with the same colour (one per step took seconds).
    colour = [(UP_COLOURS if g >= 0 else DOWN_COLOURS)[b] for g, b in zip(grade, bins)]
    start = 0
    for i in range(1, len(colour) + 1):
        if i == len(colour) or colour[i] != colour[start]:
            ax.fill_between(km[start:i + 1], base, ele[start:i + 1], color=colour[start],
                            linewidth=0)
            start = i
    ax.plot(km, ele, color="#333333", linewidth=0.8)
    if "ele_raw" in points and points["ele_raw"].notna().any():
        ax.plot(km, points["ele_raw"], color="#888888", linewidth=0.6, linestyle=":",
                label="recorded height")
    for _, s in sections.iterrows():
        if s["type"] == "flat":
            continue
        ax.axvline(s["from_km"], color="#555555", linewidth=0.4, alpha=0.5)
        mid = (s["from_km"] + s["to_km"]) / 2
        top = max(s["ele_from_m"], s["ele_to_m"])
        ax.annotate(f"{s['avg_grade_pct']:+.0f}%", (mid, top), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=7, color="#333333")
    ax.set_xlim(km[0], km[-1])
    ax.set_ylim(base, np.nanmax(ele) + 0.12 * (np.nanmax(ele) - base))
    if strip:
        types = points["trail_type"].to_numpy()
        start = 0
        for i in range(1, len(types) + 1):
            if i == len(types) or types[i] != types[start]:
                sx.axvspan(km[start], km[min(i, len(km) - 1)], color=TYPE_COLOURS[types[start]],
                           linewidth=0)
                start = i
        sx.set_yticks([])
        sx.set_xlabel("km")
        present = [t for t in TYPE_COLOURS if (types == t).any()]
        type_legend = [Patch(facecolor=TYPE_COLOURS[t], edgecolor="#999999", label=t)
                       for t in present]
        sx.legend(handles=type_legend, ncol=len(type_legend), fontsize=7, loc="upper center",
                  bbox_to_anchor=(0.5, -1.5), frameon=False)
    else:
        ax.set_xlabel("km")
    ax.set_ylabel("m")
    ax.set_title(title, fontsize=10, loc="left")
    legend = [Patch(color=UP_COLOURS[i], label=f"up {BIN_LABELS[i]}%") for i in range(1, 5)]
    legend += [Patch(color=DOWN_COLOURS[i], label=f"down {BIN_LABELS[i]}%") for i in range(1, 5)]
    if strip:
        sx.add_artist(sx.get_legend())
        sx.legend(handles=legend, ncol=8, fontsize=7, loc="upper center",
                  bbox_to_anchor=(0.5, -2.6), frameon=False)
    else:
        ax.legend(handles=legend, ncol=8, fontsize=7, loc="upper center",
                  bbox_to_anchor=(0.5, -0.16), frameon=False)
    if note:
        fig.text(0.01, 0.01, note, fontsize=6, color="#777777")
    ax.grid(alpha=0.25, linewidth=0.5)
    if strip:
        fig.subplots_adjust(left=0.06, right=0.99, top=0.94, bottom=0.26)
    else:
        fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
