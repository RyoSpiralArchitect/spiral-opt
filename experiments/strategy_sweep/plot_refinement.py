"""Plot two diagnostic replays, excluded from all study counts.

Select the lowest fresh transfer block ID (128..383) with a negative fixed4
scout_best for flat_needle, width 0.015, B256. Selection uses only the original
grid observation. Check both replays against the chosen block's archived rows.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from panel import BOUNDS, make_blocks, make_objective
from spiral_bracket import minimize_bracket_1d

WIDTH = 0.015
BUDGET = 256
ARMS = ("fixed4", "anchored")


def select(raw):
    baseline = {}
    anchored = {}
    with gzip.open(raw, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (row["panel"], row["family"], row["width"], row["budget"]) != (
                "transfer", "flat_needle", WIDTH, BUDGET
            ) or row["arm"] not in ARMS:
                continue
            dest = baseline if row["arm"] == "fixed4" else anchored
            if row.get("error") or row["block"] in dest:
                raise ValueError("failed or duplicate canonical row")
            dest[row["block"]] = row
    if set(baseline) != set(range(128, 384)) or set(anchored) != set(baseline):
        raise ValueError("incomplete fresh transfer panel")
    block = min(i for i, row in baseline.items() if row["scout_best"] < 0)
    return block, (baseline[block], anchored[block])


def trace(params, row):
    objective = make_objective(params, "flat_needle", WIDTH)
    samples = []
    def evaluate(x):
        value = objective(x)
        samples.append((x, value))
        return value
    result = minimize_bracket_1d(evaluate, BOUNDS, BUDGET, anchored=(row["arm"] == "anchored"))
    for field in ("x", "fun", "scout_calls", "scout_best", "physical", "logical", "refinement_calls"):
        if result[field] != row[field]:
            raise ValueError(f"diagnostic replay disagrees with archive at {field}")
    n = result["scout_calls"]
    grid_best = min(samples[:n], key=lambda p: p[1])
    best = grid_best[1]
    offsets, gaps = [], []
    for x, y in [grid_best, *samples[n:]]:
        offsets.append((x - params["center"])/WIDTH)
        best = min(best, y)
        gaps.append(best + 1.0)
    return offsets, gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="completed second-wave JSONL.GZ")
    parser.add_argument("output", type=Path, help="new PNG path")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    block, rows = select(args.raw)
    params = make_blocks("transfer", block + 1)[block]
    lines = [trace(params, r) for r in rows]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, (positions, gaps) = plt.subplots(1, 2, figsize=(9.6, 4.3))
    fig.subplots_adjust(top=0.77, bottom=0.23, left=0.095, right=0.98, wspace=0.32)
    fig.suptitle("Refining a valley found by the initial grid", x=0.052, y=0.97,
                 fontsize=15, fontweight="bold", ha="left", color="#20333b")
    fig.text(0.052, 0.875, f"Fresh transfer block {block}   ·   Flat needle, width 0.015   ·   "
             f"208 grid evaluations, total cap 256", fontsize=10, color="#4d5e67")
    positions.axhspan(-1, 1, color="#e4ede7", zorder=0)
    positions.axhline(0, color="#64766e", linewidth=1, zorder=1)
    gaps.axhline(0.01, linestyle=":", color="#475953", linewidth=1, zorder=1)
    for (offsets, best), label, color, marker in zip(
        lines, ("Fixed four-bracket rule", "Incumbent-anchored rule"),
        ("#aa5729", "#146b74"), ("s", "o")
    ):
        for axis, values in ((positions, offsets), (gaps, best)):
            axis.plot(range(len(values)), values, color=color, label=label, marker=marker,
                      linewidth=1.7, markersize=4.1, markeredgewidth=0.55, markeredgecolor="white")
    positions.set_ylabel("Probe offset from center / well width")
    gaps.set_ylabel("Best gap to the known minimum")
    gaps.set_yscale("symlog", linthresh=0.0001)
    ymax = max(0.012, *(max(g) * 1.35 for _, g in lines))
    gaps.set_ylim(0, ymax)
    ticks = [t for t in (0, 0.0001, 0.001, 0.01, 0.1, 1.0) if t < ymax]
    gaps.set_yticks(ticks, labels=[f"{t:g}" for t in ticks])
    gaps.annotate("Target 0.01", xy=(0.97, 0.01), xycoords=("axes fraction", "data"),
                  xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color="#465951")
    for ax in (positions, gaps):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.set_xlabel("Local evaluation (0 = grid incumbent)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.13)
    handles, labels = positions.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.01))
    with args.output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=175, facecolor="white",
                    metadata={"Description": __doc__})
    plt.close(fig)
    print(json.dumps({"block": block, "center": params["center"], "grid_gap": rows[0]["scout_best"] + 1,
                      "fixed4_gap": rows[0]["gap"], "anchored_gap": rows[1]["gap"],
                      "physical_calls": [r["physical"] for r in rows]}, allow_nan=False))


if __name__ == "__main__":
    main()
