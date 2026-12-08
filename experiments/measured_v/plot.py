"""Plot matched straight-V net changes and family-specific gross threshold crossings."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from experiments.measured_v import design


LANDSCAPES = (("nominal", "Original"), ("amplitude", "Amplitude"),
              ("depth", "Depth"), ("independent", "Both independent"),
              ("ratio_preserved", "Fixed ratio"), ("quartic", "Quartic background"))


def figure(folder, out):
    scores = [json.loads((folder / (p + ".json")).read_text()) for p in design.PANELS]
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#adb8be", "text.color": "#1c313a",
                         "axes.labelcolor": "#263e47", "xtick.color": "#485c66", "ytick.color": "#263e47"}):
        fig, (net, gross) = plt.subplots(1, 2, figsize=(11.7, 4.55), gridspec_kw={"width_ratios": [1.15, 1]})
        fig.subplots_adjust(left=.144, right=.985, bottom=.2, top=.80, wspace=.51)
        for ax in (net, gross):
            ax.axvline(0, color="#788c94", linewidth=.8)
            ax.grid(axis="x", color="#dce3e5", linewidth=.6)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0, pad=6)
        net.set_title("Net change on straight V wells", loc="left", fontweight="bold", pad=28, fontsize=13)
        net.text(0, 1.045, "Same +⅛ grid and widths  ·  center-paired 99% intervals",
                 transform=net.transAxes, fontsize=9, color="#536a74")
        for j, (panel, marker, color) in enumerate((("A", "o", "#007c75"), ("B", "D", "#a44c12"))):
            for i, (key, _) in enumerate(LANDSCAPES):
                row = scores[j]["blocks"][key]["comparisons"]["diagnostic_vs_parent"]["strict"]
                x = row["gain"] * 100_000
                lo, hi = [v * 100_000 for v in row["ci99"]]
                net.errorbar(x, i + (j - .5) * .25, xerr=[[x - lo], [hi - x]], fmt=marker,
                             label="Panel " + panel if i == 0 else None, color=color,
                             capsize=2.8, elinewidth=1.3, markersize=4.7)
        net.set_yticks(range(len(LANDSCAPES)), [label for _, label in LANDSCAPES])
        net.set_ylim(len(LANDSCAPES)-.5, -.5)
        net.set_xlabel("Additional strict hits per 100,000 cases", labelpad=6)
        net.legend(frameon=False, ncols=2, fontsize=8, loc="upper left", bbox_to_anchor=(0,-.18))
        gross.set_title("Gains and losses by well shape", loc="left", fontweight="bold", pad=28, fontsize=13)
        gross.text(0, 1.045, "All 54 conditions  ·  independent panels pooled",
                   transform=gross.transAxes, fontsize=9, color="#536a74")
        for i, name in enumerate(("Straight V", "Quadratic", "Ripple decoy")):
            slots = [s for s, (_, family, _, _) in enumerate(design.CELLS) if family == i]
            rows = [score["per_slot"][s] for score in scores for s in slots]
            n = sum(row["cases"] for row in rows)
            for kind, sign, color in (("gained", 1, "#007c75"), ("lost", -1, "#ae5437")):
                count = sum(row["comparisons"]["diagnostic_vs_parent"]["strict"][kind] for row in rows)
                gross.barh(i, sign * 100_000 * count / n, height=.45, color=color,
                           label=kind.capitalize() if i == 0 else None)
        gross.set_yticks(range(3), ("Straight V", "Quadratic", "Ripple decoy"))
        gross.set_ylim(2.6, -.6)
        gross.set_xlabel("Strict hits gained (+) and lost (−) per 100,000", labelpad=6)
        gross.legend(frameon=False, ncols=2, fontsize=8, loc="upper left", bbox_to_anchor=(0,-.18))
        fig.suptitle("Strict hits (gap ≤ 0.001) at 256 calls relative to parent rule 119", x=.02, ha="left",
                     y=.985, fontsize=17, fontweight="bold")
        fig.savefig(out, dpi=150, facecolor="white", metadata={"Software": "spiral-opt"})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    figure(args.results, args.out)
