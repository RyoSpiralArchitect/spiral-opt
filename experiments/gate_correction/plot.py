"""Plot the paired effect over the previous gate and the origin of the strict changes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


def draw(root, output):
    panels = [json.loads((root/stage/"summary.json").read_text()) for stage in ("confirm", "transfer")]
    colors = ("#195a87", "#206b51")
    bar_colors = ("#963e34", "#206b51")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False}):
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained", sharex="row")
        for col, (panel, title) in enumerate(zip(panels, ("Familiar families", "Affine families"))):
            ax = axes[0, col]
            ax.set_title(f"{title}  ·  {panel['matched_cases']:,} paired cases", loc="left", fontweight="bold", fontsize=12)
            for y, (level, color) in enumerate(zip(("strict", "primary"), colors)):
                row = panel["paired"]["previous"][level]
                mid = row["gain"]*100000
                left, right = (end*100000 for end in row["ci99"])
                ax.errorbar(mid, y, xerr=[[mid-left], [right-mid]], fmt="o", color=color,
                            markersize=6, capsize=4, linewidth=1.7, zorder=3)
                ax.annotate(f"{mid:+.2f}  [{left:+.2f}, {right:+.2f}]", (mid, y), xytext=(0, 12),
                            textcoords="offset points", va="bottom", ha="center", fontsize=9, color=color)
            ax.set_yticks([0, 1], ["Gap 0.001", "Gap 0.01"])
            ax.set_ylim(-.50, 1.62)
            ax.set_xlabel("Additional successes per 100,000 cases")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax = axes[1, col]
            groups = [panel["routing"].get(key, {}) for key in ("2to4", "4to2")]
            for j, group in enumerate(groups):
                lost, rescued = group.get("losses", 0), group.get("rescues", 0)
                for value, color in zip((-lost, rescued), bar_colors):
                    ax.barh(j, value, height=.42, color=color)
                    if value:
                        ax.annotate(f"{value:+}", (value, j), xytext=(-5 if value < 0 else 5, 0),
                                    textcoords="offset points", va="center",
                                    ha="right" if value < 0 else "left", color=color, fontweight="bold")
            ax.set_title("Strict successes gained or lost when switching", loc="left", fontsize=10)
            ax.set_yticks([0, 1], ["Wait → polish", "Polish → wait"])
            ax.set_ylim(1.55, -.55)
            ax.set_xlabel("Matched cases at gap 0.001")
            ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        for ax in axes.flat:
            ax.axvline(0, color="#69757b", linewidth=.9)
            ax.grid(axis="x", color="#dce2e5", linewidth=.7)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
        limits = [v*100000 for panel in panels for level in ("strict", "primary")
                  for v in panel["paired"]["previous"][level]["ci99"]]
        low, high = min(0., *limits), max(0., *limits)
        pad = .18*max(1., high-low)
        axes[0, 0].set_xlim(low-pad, high+pad)
        switches = [p["routing"].get(k, {}) for p in panels for k in ("2to4", "4to2")]
        low, high = -max(g.get("losses", 0) for g in switches), max(g.get("rescues", 0) for g in switches)
        pad = .15*max(1, high-low)
        axes[1, 0].set_xlim(low-pad, high+pad)
        fig.suptitle("Revising the choice with four evaluations left", x=.02, ha="left", fontsize=16, fontweight="bold")
        fig.supxlabel("Upper panels show differences from the previous gate with paired 99% intervals across independent blocks.",
                      fontsize=9, color="#37454b")
        fig.savefig(output, dpi=165, bbox_inches="tight", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    draw(args.results, args.output or args.results/"comparison.png")
