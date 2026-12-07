"""Plot historical rejection reasons and fresh paired gains at the strict threshold."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from experiments.flank_reopen import design


def plot(folder, target):
    widths = design.previous.WIDTHS[2:]
    diagnosis = json.loads((folder / "diagnosis.json").read_text())["by_primary_slot"]
    panels = {p: json.loads((folder / f"{p}.json").read_text()) for p in design.PANELS}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.7))
    fig.subplots_adjust(left=.11, right=.98, bottom=.25, top=.70, wspace=.47)
    fig.text(.05, .92, "Where the parent missed a straight V", fontsize=16, weight="bold", color="#172c3b")
    fig.text(.05, .84, "Objective gap ≤ 0.001  ·  256 evaluations  ·  three shifted scout grids", fontsize=10)
    labels = [str(w) for w in widths]
    a.set_title("Earlier cases", loc="left", weight="bold", fontsize=12, pad=12)
    for i, width in enumerate(widths):
        slots = [str(s) for s in design.PRIMARY if design.CELLS[s][2] == width]
        reasons = ["long_below_four", "flat_long_short_rejected"]
        first, second = [sum(diagnosis[p][s][reason]["count"] for p in design.PANELS for s in slots)
                         for reason in reasons]
        a.barh(i, first, height=.42, color="#19746f", label="Long span below 4" if i == 0 else None)
        a.barh(i, second, left=first, height=.42, color="#a9cec6",
               label="Short span failed later tests" if i == 0 else None)
        a.text(first+second+350, i, f"{first+second:,}", va="center", fontsize=9)
    a.set_xlim(0, 29000)
    a.set_xticks([0, 10000, 20000])
    a.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    a.set_xlabel("Earlier recoverable misses (cases)")
    a.legend(loc="upper left", bbox_to_anchor=(-.02, -.35), fontsize=8, frameon=False)
    b.set_title("Independent confirmation", loc="left", weight="bold", fontsize=12, pad=12)
    for j, (panel, d) in enumerate(panels.items()):
        for i, width in enumerate(widths):
            result = d["branches"]["selected"]["blocks"][f"width-{width}"]["strict"]
            gain = 100000 * result["gain"]
            lo, hi = [100000*x for x in result["ci99"]]
            b.errorbar(gain, i+(j-.5)*.25, xerr=[[gain-lo], [hi-gain]], capsize=4,
                       fmt=("o", "s")[j], color=("#19746f", "#b25429")[j], ms=5,
                       label=panel[-1].upper() if i == 0 else None)
    b.set_xlabel("Extra successes per 100,000 cases (99% CI)")
    b.set_xlim(left=0)
    b.legend(loc="upper left", bbox_to_anchor=(-.02, -.35), ncol=2, fontsize=8, frameon=False)
    a.set_ylabel("Valley width")
    for ax in (a, b):
        ax.set_yticks(range(2), labels)
        ax.set_ylim(1.53, -.53)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#dce3e5", linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=5)
    fig.savefig(target, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.target)
