"""Plot the fitted slope intervals on A and the two recovery rates on held-out B."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiments.phase_slope import design


def plot(source, dest):
    lookup = json.loads((source / "lookup-a.json").read_text())
    fixed = json.loads((source / "confirm-b.json").read_text())["phases"]
    held_out = json.loads((source / "lookup-confirm-b.json").read_text())["by_phase_ticks"]
    phases = [(0, "0"), (-1, "−¼"), (1, "+¼"), (2, "+½")]
    interval_color, fixed_color, lookup_color = "#126961", "#54518a", "#ae4b25"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 5.1),
                                      gridspec_kw={"width_ratios": [1, 1.17]})
    fig.subplots_adjust(left=.075, right=.98, bottom=.21, top=.73, wspace=.29)

    reference = (design.RAW_LOW + design.RAW_HIGH) / 2
    for row, (tick, _) in enumerate(phases):
        for low, high, count in lookup[str(tick)].values():
            lo = float.fromhex(low) / reference
            hi = float.fromhex(high) / reference
            left.plot([lo, hi], [row, row], color=interval_color)
            left.scatter([(lo + hi) / 2], [row], s=14 + 7 * math.log2(count),
                         facecolor=interval_color, alpha=.72, zorder=3)
    left.set_xscale("symlog", linthresh=1, linscale=.8)
    left.set_xlim(-60, 2.2)
    left.set_xticks([-40, -10, -1, 0, 1], ["−40", "−10", "−1", "0", "1"])
    left.axvline(1, color="#52625f", linestyle="--", linewidth=1.6)
    left.set_title("Slope ratios for recoverable V wells on A", loc="left", weight="bold", fontsize=12)
    left.set_xlabel("Signed slope ratio / original-grid reference")
    left.set_ylabel("Scout shift (grid cells)")

    for row, (tick, _) in enumerate(phases):
        linear = fixed[str(tick)]["families"]["linear_well"]["strict"]
        conditional = held_out[str(tick)]["linear_well"]["strict"]
        remaining = linear["residual"]
        assert conditional["eligible_opportunities"] == remaining
        methods = ((row - .17, linear["recovered"]["raw"], fixed_color),
                   (row + .17, conditional["saved"], lookup_color))
        for y, recovered, color in methods:
            if remaining:
                percent = 100 * recovered / remaining
                right.barh(y, percent, height=.24, color=color, zorder=2)
                right.plot(percent, y, "o", markersize=3, color=color)
            label = f"{recovered:,} / {remaining:,}" if remaining else "no opportunities"
            right.text(103, y, label, va="center", fontsize=8.5, color=color)
    right.set_xlim(-3, 149)
    right.set_xticks([0, 25, 50, 75, 100])
    right.set_title("Recovery on held-out B", loc="left", weight="bold", fontsize=12)
    right.set_xlabel("Available 0.001 hits recovered (%)")

    for axis in (left, right):
        axis.set_yticks(range(len(phases)), [label for _, label in phases])
        axis.set_ylim(3.5, -.5)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", color="#e1e6e5")
        axis.set_axisbelow(True)
    fig.suptitle("Moving the scout grid changes the outer slope of the valley",
                 x=.075, y=.975, ha="left", fontsize=17, weight="bold")
    legend = [
        Line2D([], [], ls="", marker="o", color=interval_color, label="Measured interval on A"),
        Line2D([], [], ls="--", color="#52625f", label="Original-grid reference"),
        Line2D([], [], lw=5, color=fixed_color, label="Fixed ratio on B"),
        Line2D([], [], lw=5, color=lookup_color, label="A interval table on B"),
    ]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.068, .9),
               ncol=4, frameon=False, fontsize=9)
    fig.text(.075, .055, "Dots group cases by their two outer observations. "
             "Counts show rescued / available straight-V hits at 256 evaluations.",
             fontsize=9, color="#47534f")
    fig.savefig(dest, dpi=155, facecolor="white", metadata={"Software": "spiral-opt"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    plot(args.source, args.dest)
