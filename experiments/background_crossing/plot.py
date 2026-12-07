"""Plot paired changes in strict hits and post-decision agreement with the true floor."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

from experiments.background_crossing import design


def plot(folder, target):
    scores = [json.loads((folder / (p + ".json")).read_text()) for p in design.PANELS]
    diagnostic = [json.loads((folder / (p + "-symmetry.json")).read_text())["populations"]
                  for p in design.PANELS]
    labels = ("Original", "Amplitude only", "Depth only", "Both independent",
              "Ratio preserved", "Quartic background")
    red, green = "#a24431", "#1f7467"
    navy, ochre = "#24547a", "#bd6b32"

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.8),
                               gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=.19, right=.965, wspace=.26, top=.72, bottom=.27)
    fig.text(.045, .94, "Does the background still predict the V floor?",
             fontsize=17, weight="bold", color="#1d3242")
    fig.text(.045, .865, "Two independent panels  ·  +⅛ grid  ·  two widths  ·  256 evaluations",
             fontsize=11)
    a.set_xscale("symlog", linthresh=2)
    a.axvline(0, color="#829099", lw=.8)
    extremes = []
    for i, name in enumerate(design.REGIMES):
        slots = [j for j, (tick, _, _, v) in enumerate(design.CELLS) if tick == 1 and v == i]
        totals = {}
        for key in ("strict_saved", "strict_lost"):
            totals[key] = sum(s["branches"][str(s["rules"]["diagnostic"])]["per_slot"][j][key]
                              for s in scores for j in slots)
        lost, gained = -totals["strict_lost"], totals["strict_saved"]
        extremes.append((lost, gained))
        if lost == gained == 0:
            a.plot(0, i, "|", color="#526169", ms=8)
            a.annotate("0", (0, i), xytext=(5, 0), textcoords="offset points",
                       va="center", fontsize=8, color="#526169")
        else:
            for change, color, align, offset in ((lost, red, "right", -5), (gained, green, "left", 5)):
                a.plot([0, change], [i, i], color=color, lw=2)
                a.plot(change, i, "o", color=color, ms=4)
                a.annotate(f"{abs(change):,}", (change, i), xytext=(offset, 0),
                           textcoords="offset points", ha=align, va="center", fontsize=8, color=color)
        sample = sum(s[name]["cases"] for s in diagnostic)
        if sample:
            for k, (key, color, marker) in enumerate((("midpoint", navy, "o"),
                                                      ("inferred_floor", ochre, "s"))):
                if not any(s[name][key]["count"] for s in diagnostic):
                    b.text(2., i+.14, "No floor estimate", color=color, va="center", fontsize=8)
                    continue
                hits = sum(s[name][key]["within_1e_12"] for s in diagnostic)
                b.plot(100 * hits / sample, i + (k - .5) * .26, marker=marker, color=color, ms=6)
    lo = min(v[0] for v in extremes)
    hi = max(v[1] for v in extremes)
    a.set_xlim(min(-8, 3.2 * lo), max(8, 4.2 * hi))
    ticks = [t for t in (-100, -10, 0, 10, 100, 1000, 10000)
             if a.get_xlim()[0] < t < a.get_xlim()[1]]
    a.set_xticks(ticks, [f"{abs(x):,}" for x in ticks])
    a.set_title("Change in successes at gap ≤ 0.001", loc="left", weight="bold", fontsize=12)
    a.set_xlabel("Lost  ←     Cases (symmetric log scale)     →  Gained", labelpad=9)
    a.set_yticks(range(len(labels)), labels)
    b.set_title("Height within 10⁻¹² of the true floor", loc="left", weight="bold", fontsize=12)
    b.set_xlabel("Share of sampled straight-V residuals (%)", labelpad=9)
    b.set_xlim(-4, 104)
    b.set_xticks([0, 25, 50, 75, 100])
    b.set_yticks(range(len(labels)), [""] * len(labels))
    b.legend(handles=[Line2D([], [], marker="o", ls="", color=navy, label="Predicted / measured height midpoint"),
                      Line2D([], [], marker="s", ls="", color=ochre, label="Floor inferred from the background")],
             loc="upper left", bbox_to_anchor=(-.03, -.23), frameon=False, fontsize=9)
    for ax in (a, b):
        ax.set_ylim(len(labels) - .5, -.55)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#dfe5e8", lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5)
    n = sum(s["centers"] for s in scores) * 6
    fig.text(.045, .035, f"Each row covers {n:,} matched cases across three families.  "
                        "Height diagnostics sample up to 256 eligible residuals per panel.",
             color="#51616b", fontsize=9)
    fig.savefig(target, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.out)
