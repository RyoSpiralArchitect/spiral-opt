"""Draw the two prespecified comparators at the budget where the policy can change."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS = Path(__file__).with_name("results")


def panel(ax, domain, title, ticks, limits):
    colors = {"a": "#00695d", "b": "#a14b12"}
    markers = {"a": "o", "b": "D"}
    for letter, offset in (("a", .11), ("b", -.11)):
        document = json.loads((RESULTS / f"{domain}-{letter}.json").read_text())
        comparisons = document["groups"]["256"]["strict"]["against"]
        for row, ref in ((1, "budget"), (0, "three")):
            effect = comparisons[ref]
            gain = effect["gain"] * 100_000
            lo, hi = (value * 100_000 for value in effect["ci99"])
            ax.errorbar(gain, row + offset, xerr=[[gain - lo], [hi - gain]], fmt=markers[letter],
                        color=colors[letter], markersize=6, capsize=3, elinewidth=1.6)
    ax.set_title(title, fontsize=12, loc="left", fontweight="bold", pad=12)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_ylim(-.46, 1.43)
    ax.set_yticks([1, 0], ["vs 512-only rule", "vs three-valley rule"])
    ax.axvline(0, color="#626b73", lw=1, zorder=0)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#abb1b5")


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), sharey=True)
    fig.subplots_adjust(left=.18, right=.97, bottom=.28, top=.72, wspace=.18)
    panel(axes[0], "familiar", "Original four families", [0, 1, 2, 3], (-.35, 3.5))
    panel(axes[1], "smooth", "Smooth three-well control", [0, 20, 40, 60, 80], (-8, 85))
    fig.text(.045, .94, "Strict successes recovered at 256 evaluations",
             fontsize=17, fontweight="bold", va="center")
    symbols = [Line2D([], [], color=c, marker=m, ls="", markersize=6, label=label)
               for c, m, label in (("#00695d", "o", "A"), ("#a14b12", "D", "B"))]
    fig.legend(handles=symbols, loc="upper right", bbox_to_anchor=(.98, .98),
               ncol=2, frameon=False, handletextpad=.25, columnspacing=.9)
    fig.text(.18, .12, "Net successes per 100,000 matched cases  ·  paired 99% intervals",
             fontsize=10, color="#26333a")
    fig.text(.18, .04, "Each panel uses its own horizontal scale. The accuracy target is 0.001.",
             fontsize=9, color="#48535a")
    fig.savefig(RESULTS / "comparison.png", dpi=165, facecolor="white")
    plt.close(fig)
