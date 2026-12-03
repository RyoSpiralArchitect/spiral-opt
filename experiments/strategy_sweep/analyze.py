"""Validate a complete strategy sweep and summarize paired block outcomes."""
import argparse
import gzip
import hashlib
import json
import math
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from panel import BOUNDS, BUDGETS, FAMILIES, TRANSFER_CELLS, WIDTHS, make_blocks, make_objective
from routes import BRACKETS, ROUTES, SCOUT_PERCENT


BLOCK_COUNTS = {"dev": 128, "holdout": 256, "transfer": 128}
CONTROLS = ("compact", "grid", "scout50", "bracket1_12")
SOLVER_SEEDS = (17, 41)
TARGET = 0.01
BOOT_SEED = 2026120411
BOOT_REPEATS = 5000


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank_key(summary, route):
    row = summary[route]
    return (-row["target_rate"], row["mean_capped_gap"], row["mean_physical_calls"], route)


def read_winner(path):
    selection = json.loads(path.read_text())
    if selection["split"] != "dev" or selection["blocks"] != BLOCK_COUNTS["dev"]:
        raise ValueError("selection must come from the full development analysis")
    summary = selection["global"]
    if set(summary) != set(ROUTES):
        raise ValueError("selection omits development routes")
    winner = min(ROUTES, key=lambda route: rank_key(summary, route))
    if selection["winner"] != winner:
        raise ValueError("selection contradicts the development ranking")
    return winner


def integer(value):
    return type(value) is int


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_result(row, objective):
    route, budget = row["route"], row["budget"]
    x, fun = row["x"], row["fun"]
    if not finite(x) or not BOUNDS[0] <= x <= BOUNDS[1] or not finite(fun) or fun < -1.0:
        raise ValueError("invalid coordinate or objective value")
    if not math.isclose(fun, objective(x), rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("recorded value does not match the generated function at x")
    logical, physical, hits, scouts = (row[k] for k in ("logical", "physical", "cache_hits", "scout_calls"))
    if not all(integer(n) for n in (logical, physical, hits, scouts)):
        raise ValueError("non-integer ledger")
    if not (0 < physical <= logical <= budget and logical == physical + hits and 0 <= scouts <= physical):
        raise ValueError("invalid request ledger")
    if route in BRACKETS:
        k, refinement = BRACKETS[route]
        expected_scouts = budget - k * refinement
    elif route == "grid":
        expected_scouts = budget
    else:
        expected_scouts = budget * SCOUT_PERCENT.get(route, 0) // 100
    if scouts != expected_scouts or (route not in BRACKETS and logical != budget):
        raise ValueError("ledger does not match route budget")
    if (route in BRACKETS or route == "grid") and hits:
        raise ValueError("grid/bracket ledger contains solver cache hits")
    baseline = row["scout_best"]
    if scouts == 0:
        if baseline is not None:
            raise ValueError("compact route has a scout incumbent")
    elif not finite(baseline) or baseline < fun or (route == "grid" and baseline != fun):
        raise ValueError("scout incumbent contradicts final incumbent")
    return fun + 1.0, physical, logical


def load_panel(path, split, routes):
    blocks = make_blocks(split, BLOCK_COUNTS[split])
    family_widths = TRANSFER_CELLS if split == "transfer" else product(FAMILIES, WIDTHS)
    cells = [(family, width, budget) for family, width in family_widths for budget in BUDGETS]
    cell_index = {key: i for i, key in enumerate(cells)}
    objectives = {(b["id"], f, w): make_objective(b, f, w)
                  for b in blocks for f, w in {(c[0], c[1]) for c in cells}}
    seeds = {r: (SOLVER_SEEDS if r == "compact" or r in SCOUT_PERCENT else (None,)) for r in routes}
    # Columns: observed gap, physical evaluations, logical requests.
    data = {r: np.full((len(blocks), len(cells), len(seeds[r]), 3), np.nan) for r in routes}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if row.get("error") is not None:
                    raise ValueError(f"recorded failure: {row['error']}")
                block, family, width, budget = (row[k] for k in ("block", "family", "width", "budget"))
                route, seed = row["route"], row["seed"]
                if row["split"] != split or not integer(block) or not 0 <= block < len(blocks):
                    raise ValueError("invalid split or block")
                if not finite(width) or not integer(budget) or (seed is not None and not integer(seed)):
                    raise ValueError("invalid cell or seed type")
                cell = cell_index[family, width, budget]
                dest = data[route][block, cell, seeds[route].index(seed)]
                if not np.isnan(dest[0]):
                    raise ValueError("duplicate trial")
                dest[:] = validate_result(row, objectives[block, family, width])
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"invalid input row {line_number}: {exc}") from exc
    for route, outcomes in data.items():
        missing = np.isnan(outcomes[..., 0])
        if np.any(missing):
            b, c, s = np.argwhere(missing)[0]
            raise ValueError(f"{int(missing.sum())} missing {route} trials; first {b}, {cells[c]}, {seeds[route][s]}")
    return cells, data


def metrics(outcomes):
    gaps, physical, logical = (outcomes[..., i] for i in range(3))
    hits = int(np.count_nonzero(gaps <= TARGET))
    return dict(rows=gaps.size, target_hits=hits, target_rate=hits / gaps.size,
                mean_capped_gap=float(np.minimum(gaps, 1).mean(axis=-1).mean()),
                median_observed_gap=float(np.median(gaps)),
                mean_physical_calls=float(physical.mean(axis=-1).mean()),
                mean_logical_requests=float(logical.mean(axis=-1).mean()))


def comparisons(data, cells, families, winner):
    # Common units of half a cell hit assign each deterministic result and
    # the two-seed mean equal total weight in every cell of every block.
    units = {r: ((x[..., 0] <= TARGET).sum(axis=2) * (2 // x.shape[2])) for r, x in data.items()}
    n_blocks, n_cells = units[winner].shape
    samples = np.random.default_rng(BOOT_SEED).integers(0, n_blocks, size=(BOOT_REPEATS, n_blocks))
    paired = {}
    exact = {}
    for control in CONTROLS:
        deltas = units[winner] - units[control]
        by_block = deltas.sum(axis=1)
        point = Fraction(int(by_block.sum()), 2 * n_cells * n_blocks)
        bootstrap = by_block[samples].sum(axis=1) / (2 * n_cells * n_blocks)
        interval = np.quantile(bootstrap, [0.025, 0.975], method="linear").tolist()
        by_family = {}
        for family in families:
            mask = [i for i, c in enumerate(cells) if c[0] == family]
            by_family[family] = Fraction(int(deltas[:, mask].sum()), 2 * n_blocks * len(mask))
        exact[control] = point, by_family
        paired[control] = {
            "gain": float(point), "percentile_ci95": interval,
            "family_gains": {f: float(v) for f, v in by_family.items()},
            "blocks_positive": int((by_block > 0).sum()), "blocks_tied": int((by_block == 0).sum()),
            "blocks_negative": int((by_block < 0).sum()), "self_comparison": control == winner,
        }
    checks = {
        "compact_gain_at_least_0.05": exact["compact"][0] >= Fraction(1, 20),
        "scout50_gain_at_least_0.05": exact["scout50"][0] >= Fraction(1, 20),
        "compact_lower_ci_above_zero": paired["compact"]["percentile_ci95"][0] > 0,
        "scout50_lower_ci_above_zero": paired["scout50"]["percentile_ci95"][0] > 0,
        "grid_gain_nonnegative": exact["grid"][0] >= 0,
        "every_family_gain_vs_scout50_at_least_minus_0.05":
            min(exact["scout50"][1].values()) >= Fraction(-1, 20),
    }
    return paired, {"passed": all(checks.values()), "checks": checks}


def analyze(split, path, selection):
    if (split == "dev") != (selection is None):
        raise ValueError("provide --selection only for holdout and transfer, using the dev summary")
    winner = read_winner(selection) if selection else None
    routes = ROUTES if winner is None else tuple(dict.fromkeys((winner, *CONTROLS)))
    cells, data = load_panel(path, split, routes)
    summary = {r: metrics(x) for r, x in data.items()}
    families = sorted({c[0] for c in cells})
    cells_out = [dict(family=f, width=w, budget=b, routes={r: metrics(x[:, i]) for r, x in data.items()})
                 for i, (f, w, b) in enumerate(cells)]
    families_out = {f: {r: metrics(x[:, [i for i, c in enumerate(cells) if c[0] == f]])
                        for r, x in data.items()} for f in families}
    result = {"split": split, "blocks": BLOCK_COUNTS[split], "rows": sum(x["rows"] for x in summary.values()),
              "raw_sha256": file_hash(path), "target_gap": TARGET,
              "global": summary, "families": families_out, "cells": cells_out}
    if split == "dev":
        result["winner"] = min(routes, key=lambda r: rank_key(summary, r))
    else:
        paired, gate = comparisons(data, cells, families, winner)
        result.update(winner=winner, selection_sha256=file_hash(selection), comparisons=paired,
                      bootstrap={"unit": "paired block", "draws": BOOT_REPEATS, "seed": BOOT_SEED,
                                 "interval": "percentile", "quantile_method": "linear"},
                      gate=gate if split == "holdout" else None,
                      bracket1_12_gate=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=BLOCK_COUNTS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    result = analyze(args.split, args.input, args.selection)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
