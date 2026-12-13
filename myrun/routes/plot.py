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
    ax.set_xlabel("km")
    ax.set_ylabel("m")
    ax.set_title(title, fontsize=10, loc="left")
    legend = [Patch(color=UP_COLOURS[i], label=f"up {BIN_LABELS[i]}%") for i in range(1, 5)]
    legend += [Patch(color=DOWN_COLOURS[i], label=f"down {BIN_LABELS[i]}%") for i in range(1, 5)]
    ax.legend(handles=legend, ncol=8, fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), frameon=False)
    if note:
        fig.text(0.01, 0.01, note, fontsize=6, color="#777777")
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
