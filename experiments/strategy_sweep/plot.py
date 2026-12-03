"""Plot a completed strategy sweep using only matplotlib, NumPy and the standard library.

Example:
    python plot.py --holdout holdout.jsonl.gz --transfer transfer.jsonl.gz \
        --selection dev_summary.json --output strategy_sweep.png
"""
import argparse
import gzip
import hashlib
import json
import math
from itertools import product
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel import BUDGETS, FAMILIES, TRANSFER_CELLS, WIDTHS

CONTROLS = ("compact", "scout50", "grid", "bracket1_12")
FAMILY_LABELS = {"hidden": "Hidden", "asymmetric": "Asymmetric",
                 "ripple_decoy": "Ripple + decoy", "smooth_multi": "Smooth multi"}
TARGET = 0.01


def load_rates(path, split, routes):
    """Validate complete pairing, then average seeds within blocks and blocks within cells."""
    n_blocks = {"holdout": 256, "transfer": 128}[split]
    pairs = TRANSFER_CELLS if split == "transfer" else product(FAMILIES, WIDTHS)
    cells = [(f, w, b) for f, w in pairs for b in BUDGETS]
    cell_index = {key: i for i, key in enumerate(cells)}
    seeds = {r: ((17, 41) if r == "compact" or r.startswith("scout") else (None,)) for r in routes}
    hits = {r: np.full((n_blocks, len(cells), len(seeds[r])), -1, dtype=np.int8) for r in routes}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line, raw in enumerate(stream, start=1):
            row = json.loads(raw)
            b, r = row["block"], row["route"]
            if ("error" in row or row["split"] != split or r not in hits
                    or type(b) is not int or not 0 <= b < n_blocks):
                raise ValueError(f"invalid {split} row {line}")
            ci = cell_index[row["family"], row["width"], row["budget"]]
            si = seeds[r].index(row["seed"])
            value = row["fun"]
            if not math.isfinite(value) or value < -1.0 or hits[r][b, ci, si] != -1:
                raise ValueError(f"invalid or duplicate {split} outcome on row {line}")
            hits[r][b, ci, si] = value + 1.0 <= TARGET
    rates = {}
    for route, trials in hits.items():
        if np.any(trials < 0):
            raise ValueError(f"incomplete {split} outcomes for {route}")
        rates[route] = trials.mean(axis=2).mean(axis=0) * 100.0
    return cells, rates


def draw_rates(ax, rates, routes, winner, title, show_labels):
    y = np.arange(len(routes))
    values = [float(rates[r].mean()) for r in routes]
    colors = ["#18736a" if r == winner else "#738394" for r in routes]
    ax.barh(y, values, height=0.61, color=colors, zorder=2)
    ax.set(yticks=y, yticklabels=routes if show_labels else [], xlim=(0, 112),
           ylim=(len(y)-0.45, -0.55), xticks=[0, 25, 50, 75, 100])
    ax.set_xlabel("Runs reaching target (%)", labelpad=4)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=13, pad=9)
    ax.grid(axis="x", color="#d6dce0", linewidth=0.8)
    ax.tick_params(axis="both", which="both", length=0, pad=5)
    ax.spines[:].set_visible(False)
    for yi, value in zip(y, values):
        ax.text(value+1.2, yi, f"{value:.1f}", va="center", fontsize=9, color="#172936")
    if show_labels:
        for label in ax.get_yticklabels():
            if label.get_text() == winner:
                label.set_color("#13695f")
                label.set_fontweight("bold")


def draw_heatmap(ax, cells, rates, winner):
    lookup = dict(zip(cells, rates[winner]-rates["scout50"]))
    columns = list(product(BUDGETS, WIDTHS))
    delta = np.array([[lookup[family, width, budget] for budget, width in columns]
                      for family in FAMILIES])
    limit = max(1.0, float(np.max(np.abs(delta))))
    image = ax.imshow(delta, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto",
                      interpolation="nearest")
    ax.set_title(f"Holdout target-rate difference     {winner} minus scout50 (percentage points)",
                 loc="left", fontweight="bold", fontsize=12, pad=10)
    ax.set(xticks=np.arange(len(columns)), xticklabels=[f"{w:g}" for _, w in columns],
           yticks=np.arange(len(FAMILIES)), yticklabels=[FAMILY_LABELS[f] for f in FAMILIES])
    ax.tick_params(axis="both", which="both", length=0, pad=6)
    ax.spines[:].set_visible(False)
    for (i, j), value in np.ndenumerate(delta):
        red, green, blue, _ = image.cmap(image.norm(value))
        lightness = 0.213 * red + 0.715 * green + 0.072 * blue
        ax.text(j, i, f"{value:+.1f}" if value else "0.0", ha="center", va="center",
                color="white" if lightness < 0.48 else "#172936", fontsize=10)
    for j, budget in enumerate(BUDGETS):
        mid = j*len(WIDTHS) + (len(WIDTHS)-1)/2
        ax.text(mid, -0.18, f"{budget} requests", ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=9.5, fontweight="bold")
        if j:
            ax.axvline(j*len(WIDTHS)-0.5, color="white", linewidth=2)
    ax.text(-0.015, -0.035, "Width", ha="right", va="top",
            transform=ax.transAxes, fontsize=9, color="#526372")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("holdout", "transfer", "selection", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    winner = selection["winner"]
    if selection["split"] != "dev" or winner not in selection["global"]:
        parser.error("supply the frozen development selection")
    routes = tuple(dict.fromkeys((winner, *CONTROLS)))
    cells, holdout = load_rates(args.holdout, "holdout", routes)
    _, transfer = load_rates(args.transfer, "transfer", routes)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": "#334653", "text.color": "#172936"}):
        fig = plt.figure(figsize=(11.5, 7.4), facecolor="white")
        layout = fig.add_gridspec(2, 2, left=0.16, right=0.965, top=0.83, bottom=0.19,
                                  hspace=0.57, wspace=0.13, height_ratios=(1.16, 1))
        fig.text(0.035, 0.955, "Reaching the target gap on synthetic 1D objectives",
                 fontsize=18, fontweight="bold", va="top")
        fig.text(0.035, 0.9, f"Target gap ≤ 0.01     •     Development selection   {winner}",
                 fontsize=11, color="#425761", va="top")
        draw_rates(fig.add_subplot(layout[0, 0]), holdout, routes, winner,
                   "Holdout  ·  256 centers", True)
        draw_rates(fig.add_subplot(layout[0, 1]), transfer, routes, winner,
                   "Transfer  ·  128 centers", False)
        draw_heatmap(fig.add_subplot(layout[1, :]), cells, holdout, winner)
        fig.text(0.035, 0.055, "Seeds are averaged within each center and cell. Each center and each cell has equal weight.",
                 fontsize=9.2, color="#425761")
        fig.text(0.035, 0.029, "Holdout uses 36 family/width/budget cells. Transfer uses 9 flat-needle cells and 3 shifted Rastrigin cells.",
                 fontsize=9.2, color="#425761")
        metadata = {k+"_sha256": digest(getattr(args, k)) for k in ("holdout", "transfer", "selection")}
        fig.savefig(args.output, format="png", dpi=185, metadata=metadata)
        plt.close(fig)


if __name__ == "__main__":
    main()
