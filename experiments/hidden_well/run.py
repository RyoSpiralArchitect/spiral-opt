"""Run the prospective 1D hidden-well quality probe without external datasets."""
import argparse
import hashlib
import json
import math
import platform
import random
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from spiral_opt import minimize_compact_terminal_1d

BOUNDS = (-16.0, 16.0)
CENTER_SEED = 2026120418
WIDTHS = (0.03, 0.12, 0.48)
BUDGETS = (128, 512)
SOLVER_SEEDS = (0, 1, 2)


def centers():
    rng = random.Random(CENTER_SEED)
    return [rng.uniform(6, 12) * rng.choice((-1, 1)) for _ in range(16)]


class Objective:
    def __init__(self, center, width):
        self.center = center
        self.width = width
        self.calls = 0
        self.lowest = math.inf

    def value(self, x):
        return min(1 - math.exp(-x * x), ((x - self.center) / self.width) ** 2 - 1)

    def __call__(self, x):
        if not BOUNDS[0] <= x <= BOUNDS[1]:
            raise ValueError(f"out-of-bounds physical call at {x}")
        value = self.value(x)
        self.calls += 1
        self.lowest = min(self.lowest, value)
        return value


def grid(objective, budget):
    low, high = BOUNDS
    points = (low + (high - low) * i / (budget - 1) for i in range(budget))
    best_x = min(points, key=objective)
    return best_x, objective.lowest, budget, budget, 0


def compact(objective, budget, seed):
    result = minimize_compact_terminal_1d(
        objective, x0=0.0, bounds=BOUNDS, seed=seed, max_requests=budget,
        polisher="contract_secant", reuse="tail", session_reuse=True,
        deterministic=True, objective_revision="hidden-well-v1",
    )
    return (result["x"], result["fun"], result["n_requests"], result["nfev"],
            result["n_cache_hits"])


def measure(center_id, center, width, budget, seed):
    objective = Objective(center, width)
    if seed is None:
        method = "grid"
        values = grid(objective, budget)
    else:
        method = "compact"
        values = compact(objective, budget, seed)
    x, fun, requests, nfev, hits = values
    if requests != budget or nfev != objective.calls or nfev + hits != requests:
        raise ValueError(f"call count mismatch in {method} on center {center_id}")
    if fun != objective.lowest or fun != objective.value(x) or fun < -1:
        raise ValueError(f"incumbent mismatch in {method} on center {center_id}")
    gap = fun + 1
    return dict(center_id=center_id, center=center, width=width, budget=budget,
                method=method, solver_seed=seed, best_x=x, best_fun=fun, gap=gap,
                discovered=objective.lowest < 0, near_optimal=gap <= 0.01,
                logical_requests=requests, physical_calls=objective.calls, cache_hits=hits)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["width"], row["budget"], row["method"])].append(row)
    summary = []
    for (width, budget, method), group in sorted(groups.items()):
        calls = [r["physical_calls"] for r in group]
        summary.append(dict(width=width, budget=budget, method=method, runs=len(group),
                            centers=len({r["center_id"] for r in group}),
                            discovered=sum(r["discovered"] for r in group),
                            near_optimal=sum(r["near_optimal"] for r in group),
                            physical_calls=sum(calls), physical_call_range=[min(calls), max(calls)],
                            logical_requests=sum(r["logical_requests"] for r in group)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    panel = centers()
    rows = [measure(i, c, w, b, s) for i, c in enumerate(panel) for w in WIDTHS
            for b in BUDGETS for s in (None, *SOLVER_SEEDS)]
    sources = [HERE / "PROTOCOL.md", Path(__file__).resolve(), ROOT / "spiral_opt.py"]
    result = dict(center_seed=CENTER_SEED, centers=panel,
                  environment=dict(python=platform.python_version(), numpy=version("numpy"),
                                   scipy=version("scipy"), system=platform.system(),
                                   machine=platform.machine()),
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sources},
                  summary=summarize(rows), rows=rows)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
