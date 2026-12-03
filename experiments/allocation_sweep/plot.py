"""Plot the 36 screened allocators and the locked winner's two holdouts."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


CONTROL = "p12-interleave"
ROOT = Path(__file__).resolve().parent
INK = "#173140"
MUTED = "#4b626b"
TEAL = "#006b61"
RUST = "#9a4030"
MID = "#f6f5ef"
CMAP = LinearSegmentedColormap.from_list("effect", [RUST, MID, TEAL])
FAMILIES = {
    "flat_needle": "Flat needle", "hidden": "Hidden well", "asymmetric": "Asymmetric well",
    "ripple_decoy": "Ripple + decoy", "cusp": "Cusp", "double_basin": "Double basin",
    "chirp": "Chirp", "edge_well": "Edge well",
}


def effect(scores, candidate):
    return 100 * (scores[candidate]["target_rate"] - scores[CONTROL]["target_rate"])


def signed(value):
    return f"{value:+.2f}".replace("-", "−") if abs(value) >= 0.005 else "0.00"


def screen_heatmap(fig, report):
    overall = report["overall"]
    variants = [(gap, order) for gap in ("wide", "low") for order in ("best", "round")]
    rows = [(floor, stale) for floor in (0, 12, 24) for stale in (2, 4, 8)]
    ids = [[f"e{floor}-s{stale}-{gap}-{order}" for gap, order in variants] for floor, stale in rows]
    values = [[effect(overall, rule) for rule in row] for row in ids]
    limit = max(0.1, max(abs(v) for row in values for v in row))
    norm = Normalize(vmin=-limit, vmax=limit)
    ax = fig.add_axes((0.115, 0.202, 0.345, 0.495))
    ax.imshow(values, aspect="auto", cmap=CMAP, norm=norm, interpolation="nearest")
    ax.set_xticks(range(4), ["Best", "Round", "Best", "Round"])
    ax.set_yticks(range(9), [str(stale) for _, stale in rows])
    ax.tick_params(axis="x", labeltop=True, labelbottom=False, pad=5)
    ax.tick_params(length=0, labelsize=9, colors=INK)
    ax.spines[:].set_visible(False)
    for i, (row_ids, row_values) in enumerate(zip(ids, values)):
        for j, (rule, value) in enumerate(zip(row_ids, row_values)):
            ax.text(j, i, signed(value), ha="center", va="center", fontsize=10,
                    color="white" if abs(value)/limit > .62 else INK,
                    fontweight="bold" if rule == report["winner"] else "normal")
            if rule == report["winner"]:
                ax.add_patch(Rectangle((j-.46, i-.42), .92, .84, fill=False,
                                       linewidth=2.1, edgecolor=INK, zorder=3))
    for index in range(1, 9):
        ax.axhline(index-.5, color="white", linewidth=2.7 if index%3==0 else .7)
    for index in range(1, 4):
        ax.axvline(index-.5, color="white", linewidth=2.7 if index==2 else .7)
    for x, label in ((.25, "Spread across gaps"), (.75, "Low endpoint")):
        ax.text(x, 1.105, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=10,
                color=INK, fontweight="bold")
    for r, label in ((1, "0"), (4, "12"), (7, "24")):
        ax.annotate(label, xy=(0, r), xycoords=("axes fraction", "data"), xytext=(-54, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=12,
                    fontweight="bold", color=INK)
    ax.annotate("Floor", xy=(0, 1), xycoords="axes fraction", xytext=(-54, 6),
                textcoords="offset points", ha="right", fontsize=9, color=MUTED)
    ax.annotate("Stale", xy=(0, 1), xycoords="axes fraction", xytext=(-3, 6),
                textcoords="offset points", ha="right", fontsize=9, color=MUTED)


def holdout_forest(fig, verification, transfer):
    ax = fig.add_axes((.672, .220, .274, .548))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, colors=MUTED)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="x", color="#e2e5e2", linewidth=.9)
    ax.axvline(0, color=MUTED, linewidth=1.1, zorder=1)
    labels, positions, points = [], [], []
    for report, y, title in ((verification, 10, "Confirmation"), (transfer, 4, "Transfer")):
        winner = report["winner"]
        pooled = report["paired"]["primary"]
        gain = 100 * pooled["gain"]
        low, high = [100*v for v in pooled["ci95"]]
        ax.errorbar(gain, y, xerr=[[gain-low], [high-gain]], fmt="D", markersize=5.5,
                    color=INK, capsize=3.5, linewidth=1.7, zorder=3)
        points.extend((low, high))
        labels.append(f"{title}  ·  {report['blocks']:,}")
        positions.append(y)
        for j, (family, scores) in enumerate(report["families"].items(), 1):
            value = effect(scores, winner)
            ax.plot(value, y-j, "o", color=TEAL if value >= 0 else RUST, ms=6, zorder=3)
            positions.append(y-j)
            labels.append(FAMILIES[family])
            points.append(value)
    ax.set_yticks(positions, labels)
    for tick, pos in zip(ax.get_yticklabels(), positions):
        if pos in (10, 4):
            tick.set_fontweight("bold")
            tick.set_color(INK)
    a, b = min(0, *points), max(0, *points)
    pad = max(.15, (b-a)*.13)
    ax.set_xlim(a-pad, b+pad)
    ax.set_ylim(-.6, 10.6)
    ax.set_xlabel("Difference in success rate (percentage points)", labelpad=8,
                  color=INK, fontsize=9.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results",
                        help="parent of screen/, confirm/, and transfer/")
    parser.add_argument("--output", type=Path, default=ROOT/"results/allocation.png")
    args = parser.parse_args()
    reports, metadata = {}, {}
    for stage in ("screen", "confirm", "transfer"):
        data = (args.results/stage/"summary.json").read_bytes()
        report = json.loads(data)
        if report["stage"] != stage or report["errors"] or report["primary"] != .01:
            raise ValueError(f"{stage} summary does not describe a completed 0.01-target panel")
        metadata[stage+"_sha256"] = hashlib.sha256(data).hexdigest()
        reports[stage] = report
    screen, confirm, transfer = (reports[s] for s in ("screen", "confirm", "transfer"))
    if not screen["winner"] == confirm["winner"] == transfer["winner"]:
        raise ValueError("verification panels must share the selected rule")
    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK}):
        fig = plt.figure(figsize=(13.0, 7.0), facecolor="white")
        fig.text(.033,.940,"Allocating the final 48 objective evaluations",fontsize=21,fontweight="bold")
        fig.text(.033,.891,"Success means reaching a normalized gap of 0.01. Differences are relative to the fixed interleaved-polish control.",
                 fontsize=11,color=MUTED)
        fig.text(.033,.802,f"Candidate screen   ·   {screen['blocks']:,} blocks",fontsize=13,fontweight="bold")
        fig.text(.547,.802,"Selected rule on fresh blocks",fontsize=13,fontweight="bold")
        screen_heatmap(fig, screen)
        holdout_forest(fig, confirm, transfer)
        fig.text(.034,.152,f"Cell values are percentage points. The outline marks {screen['winner']}.",fontsize=9.4,color=MUTED)
        fig.text(.034,.101,"Floor = minimum exploration calls. Stale = consecutive polish misses.\nColumns vary gap tie-breaking and valley priority (best value or round-robin).",
                 fontsize=9.15,color=MUTED,linespacing=1.5)
        fig.text(.547,.098,"Diamonds show pooled effects with paired 95% bootstrap intervals.\nDots show family-level differences.",
                 fontsize=9.1,color=MUTED,linespacing=1.5)
        fig.text(.034,.040,"All arms start with the same uniform grid and use objective budgets of 256 or 512.",fontsize=9.3,color=INK)
        fig.savefig(args.output, format="png", dpi=180, metadata=metadata)
        plt.close(fig)


if __name__ == "__main__":
    main()
