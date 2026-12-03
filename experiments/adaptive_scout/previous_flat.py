"""Reconstruct discovery in the archived precision check without evaluating objectives."""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.strategy_sweep import panel

WIDTH = 0.015


def grid_and_midpoints(budget):
    n = budget - 48
    lo, hi = panel.BOUNDS
    grid = [hi if i == n - 1 else lo + (hi - lo) * (i / (n - 1)) for i in range(n)]
    # The well can contain at most one grid point. Hit or miss, the grid has
    # one discrete minimum (the whole plateau is one minimum on a miss).
    if min(b - a for a, b in zip(grid, grid[1:])) <= 2 * WIDTH:
        raise ValueError("single-grid-point geometry does not apply")
    midpoints = []
    for j in range(36):
        i = (2 * j + 1) * (n - 1) // 72
        midpoints.append(grid[i] + (grid[i + 1] - grid[i]) * 0.5)
    return grid, sorted(grid + midpoints)


def main():
    path = ROOT / "experiments/refinement_sweep/results/check.json"
    report = json.loads(path.read_text())
    generation = report["generation"]
    # The archived check used the strategy-panel draws, labeled "confirm",
    # with a different seed. Verify the entire sequence before using centers.
    with patch.dict(panel.SPLIT_SEEDS, confirm=generation["seed"]):
        blocks = panel.make_blocks("confirm", report["blocks"])
    compact = json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(compact).hexdigest() != generation["blocks_sha256"]:
        raise ValueError("regenerated blocks do not match archived check")

    centers = [b["center"] for b in blocks]
    print("budget  initial discovery  after midpoint discovery  archived final gap <= 0.01")
    for budget in panel.BUDGETS:
        grid, combined = grid_and_midpoints(budget)
        first = sum(any(abs(c - x) < WIDTH for x in grid) for c in centers)
        found = sum(any(abs(c - x) < WIDTH for x in combined) for c in centers)

        # After a miss all observations equal 1. The left-middle plateau
        # representative and its immediate neighbors define the sole bracket.
        middle = (len(combined) - 1) // 2
        left, right = combined[middle - 1], combined[middle + 1]
        if any(left - WIDTH < c < right + WIDTH for c in centers):
            raise ValueError("the all-flat bracket can reach a well on this panel")

        cell, = (r for r in report["cells"] if r["family"] == "flat_needle"
                 and r["width"] == WIDTH and r["budget"] == budget)
        result = cell["schedules"]["p12-interleave"]
        if result["rows"] != len(centers) or result["target_hits"] != found:
            raise ValueError("discovery count differs from archived final hit count")
        print(budget, *(f"{n}/{len(centers)}" for n in (first, found, result["target_hits"])),
              sep="\t")


if __name__ == "__main__":
    main()
