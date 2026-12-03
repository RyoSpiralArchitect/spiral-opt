"""Plot paired target-rate differences from three completed summary JSONs.

python plot.py CONFIRM.json TRANSFER.json NEIGHBORS.json NEW_FIGURE.png
Inputs are published summaries. The figure uses the signed differences and
paired block-bootstrap intervals computed by their frozen analysis.
"""
import argparse
import json
import math
from pathlib import Path

CONTROLS = {
    "prev_infill": ("Previous infill", "#136d70", "o", -0.14),
    "prev_combined": ("Previous infill + anchor", "#a45027", "s", 0.14),
}
FAMILIES = {
    "confirm": (("hidden", "Hidden well"), ("asymmetric", "Asymmetric well"),
                ("ripple_decoy", "Ripple and decoy"), ("smooth_multi", "Smooth multimodal"),
                ("flat_needle", "Flat needle"), ("rastrigin", "Rastrigin")),
    "transfer": (("cusp", "Cusp"), ("double_basin", "Double basin"),
                 ("chirp", "Chirp"), ("edge_well", "Edge well")),
}
FACTORS = ("Brackets", "Local allowance", "Initial grid", "Unused slots", "Local rule", "Allocation")
LEVELS = {"end": "end grid", "shift": "shifted grid", "expire": "expire", "infill": "infill",
          "anchor": "anchored", "gold": "golden", "parabolic": "parabolic",
          "hybrid": "hybrid", "ranked": "ranked", "equal": "equal"}


def load(path, stage):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["stage"] != stage or report["blocks"] <= 0:
        raise ValueError(f"expected completed {stage} summary")
    return report


def change(winner, alternative):
    a, b = winner.split("-"), alternative.split("-")
    if len(a) != len(FACTORS) or len(b) != len(a):
        raise ValueError("unexpected candidate identifier")
    diff = [i for i in range(len(FACTORS)) if a[i] != b[i]]
    if len(diff) != 1:
        raise ValueError(f"not a one-setting neighbor: {alternative}")
    i = diff[0]
    label = b[i][1:] if i < 2 else LEVELS[b[i]]
    return i, label


def point(axis, y, delta, interval, color, marker):
    x = 100 * delta
    lo, hi = (100 * q for q in interval)
    if not all(map(math.isfinite, (lo, x, hi))) or lo > hi:
        raise ValueError("invalid point or interval")
    axis.hlines(y, lo, hi, linewidth=1.4, color=color, zorder=2)
    axis.vlines([lo, hi], y-0.064, y+0.064, linewidth=0.9, color=color, zorder=2)
    axis.scatter([x], [y], color=color, marker=marker, s=34, edgecolors="white", linewidths=0.55, zorder=3)


def make_figure(confirm, transfer, neighbors, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    winner = confirm["winner"]
    if transfer["winner"] != winner or neighbors["winner"] != winner:
        raise ValueError("different finalists in the three summaries")
    alternatives = neighbors["neighbors"]
    if not alternatives or len(set(alternatives)) != len(alternatives):
        raise ValueError("expected distinct one-setting neighbors")
    order = sorted(alternatives, key=lambda alt: (*change(winner, alt), alt))
    fig, (family_ax, neighbor_ax) = plt.subplots(1, 2, figsize=(12.2, 5.9))
    fig.subplots_adjust(left=0.148, right=0.945, bottom=0.22, top=0.795, wspace=0.76)
    fig.suptitle("Target attainment across families and nearby settings", x=0.043, y=0.975,
                 ha="left", fontsize=17, fontweight="bold", color="#16323b")
    fig.text(0.043, 0.914, f"Selected rule: {winner}     |     Target: normalized gap ≤ 0.01",
             fontsize=10.7, color="#44545c")
    family_ax.set_title("Selected rule minus previous controls", loc="left", fontsize=12, pad=9)
    neighbor_ax.set_title("Selected rule minus one-setting alternatives", loc="left", fontsize=12, pad=9)
    ticks, labels, y = [], [], 0
    for stage, report, heading in (("confirm", confirm, "Confirmation"),
                                   ("transfer", transfer, "New transfer families")):
        family_ax.text(0, y, f"{heading} · {report['blocks']:,} blocks",
                       transform=family_ax.get_yaxis_transform(), fontsize=9.2, color="#3a5058",
                       fontweight="bold", va="center")
        y += 1
        for family, name in FAMILIES[stage]:
            ticks.append(y)
            labels.append(name)
            for control, (_, color, marker, offset) in CONTROLS.items():
                pair = report["comparisons"][control]
                point(family_ax, y+offset, pair["family_gains"][family],
                      pair["family_ci95"][family], color, marker)
            y += 1
        y += 0.7
    family_ax.set(yticks=ticks, yticklabels=labels, ylim=(ticks[-1]+0.55, -0.65))

    yticks = []
    ylabels = []
    for y, alt in enumerate(order):
        i, label = change(winner, alt)
        yticks.append(y)
        ylabels.append(f"{FACTORS[i]} → {label}")
        pair = neighbors["comparisons"][alt]
        point(neighbor_ax, y, pair["gain"], pair["percentile_ci95"], "#365968", "o")
        neighbor_ax.text(1.02, y, f"{100*pair['gain']:+.2f}",
                         transform=neighbor_ax.get_yaxis_transform(), va="center",
                         ha="left", fontsize=9, color="#314c59")
    neighbor_ax.text(0, -1.05, f"Fresh neighbor panel · {neighbors['blocks']:,} blocks",
                     transform=neighbor_ax.get_yaxis_transform(), fontsize=9.2, color="#3a5058",
                     fontweight="bold", va="center")
    neighbor_ax.set(yticks=yticks, yticklabels=ylabels, ylim=(len(order)-0.42, -1.60))
    for ax in (family_ax, neighbor_ax):
        ax.axvline(0, color="#737f82", lw=0.9, zorder=1)
        ax.grid(axis="x", lw=0.6, color="#dce2e2")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#899898")
        ax.tick_params(axis="y", length=0, pad=6, labelsize=9.6)
        ax.tick_params(axis="x", labelsize=9.5)
        ax.margins(x=0.10)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel("Target-rate difference (percentage points)", fontsize=10, labelpad=8)
    legend = [Line2D([0], [0], marker=m, color=c, lw=1.2, markersize=5.5, label=s)
              for s, c, m, _ in CONTROLS.values()]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.037, 0.069), ncol=2, frameon=False,
               fontsize=9.5)
    fig.text(0.043, 0.04, "Whiskers show 95% paired block-bootstrap intervals. Positive differences favor "
             "the selected rule. Each panel has its own horizontal scale.", fontsize=9.4, color="#46565c")
    with output.open("xb") as stream:
        fig.savefig(stream, dpi=160, format="png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("confirm", "transfer", "neighbors", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    make_figure(load(args.confirm, "confirm"), load(args.transfer, "transfer"),
                load(args.neighbors, "neighbors"), args.output)
