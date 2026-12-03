"""Validate the full trial design and select or assess the fixed candidate."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from cases import SIZES, cells, make_blocks, make_case
from spiral_refine import CANDIDATES


CONTROLS = ("prev_infill", "prev_combined", "single12", "scipy_bounded")
POLICIES = ("gold", "anchor", "parabolic", "hybrid")
FACTORS = dict(k=4, r=12, layout="end", spare="infill", local="gold", allocation="equal")
BOOT_SEED = 2026120446
BOOT_REPEATS = 5000


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rank(summary, names):
    def key(name):
        r = summary[name]
        return (-r["target_rate"], r["mean_capped_gap"], r["mean_physical_calls"], name)
    return sorted(names, key=key)


def shortlist(ranking):
    selected = ranking[:12]
    for policy in POLICIES:
        leader = next(n for n in ranking if CANDIDATES[n]["local"] == policy)
        if leader not in selected:
            selected.append(leader)
    return selected


def eligible(stage, selection):
    if stage == "screen":
        if selection:
            raise ValueError("screen takes no previous selection")
        return list(CANDIDATES)
    if not selection:
        raise ValueError("race requires a screen selection; confirm, transfer and neighbors require a race selection")
    prev = json.loads(selection.read_text())
    if stage == "race":
        if prev["stage"] != "screen" or set(prev["global"]) != set(CANDIDATES) | set(CONTROLS):
            raise ValueError("selection must describe the complete screen")
        expected = shortlist(rank(prev["global"], CANDIDATES))
        if prev["shortlist"] != expected:
            raise ValueError("screen shortlist contradicts its scores")
        return expected
    if prev["stage"] != "race":
        raise ValueError("selection must be the race readout")
    advanced = prev["candidates"]
    if not advanced or len(advanced) != len(set(advanced)) or not set(advanced) <= CANDIDATES.keys():
        raise ValueError("invalid race candidate set")
    if set(prev["global"]) != set(advanced) | set(CONTROLS):
        raise ValueError("race score coverage does not match the recorded candidates")
    winner = rank(prev["global"], advanced)[0]
    if prev["winner"] != winner:
        raise ValueError("winner contradicts the race ranking")
    if stage == "neighbors":
        selected = CANDIDATES[winner]
        neighbors = sorted(name for name, cfg in CANDIDATES.items()
                           if sum(cfg[k] != selected[k] for k in FACTORS) == 1)
        return [winner, *neighbors]
    return [winner]


def load(stage, path, routes, design):
    blocks = make_blocks(stage)
    if len(blocks) != SIZES[stage] or [b["id"] for b in blocks] != list(range(len(blocks))):
        raise ValueError("invalid block generator")
    ci = {c: i for i, c in enumerate(design)}
    ri = {r: i for i, r in enumerate(routes)}
    if len(ci) != len(design) or len(ri) != len(routes):
        raise ValueError("duplicate design cell or route")
    family_width = {(f, w) for f, w, _ in design}
    funcs = {(b["id"], f, w): make_case(b, f, w) for b in blocks for f, w in family_width}
    # Each trial stores normalized gap followed by the four callback counts.
    data = np.full((len(blocks), len(design), len(routes), 5), np.nan)
    required = {"block", "family", "width", "budget", "route", "x", "fun", "gap",
                "physical", "scout_calls", "infill_calls", "refinement_calls"}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not required.issubset(reader.fieldnames or ()) or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("missing or duplicated CSV columns")
        for number, row in enumerate(reader, 2):
            try:
                if row.get("error") or None in row:
                    raise ValueError(row.get("error") or "extra CSV fields")
                block, family, width, budget = int(row["block"]), row["family"], float(row["width"]), int(row["budget"])
                route = row["route"]
                function, bounds, minimum, scale = funcs[block, family, width]
                cell = data[block, ci[family, width, budget], ri[route]]
                if not math.isnan(cell[0]):
                    raise ValueError("duplicate trial")
                x, fun, gap = (float(row[name]) for name in ("x", "fun", "gap"))
                physical, scouts, infill, refinement = (int(row[name]) for name in
                    ("physical", "scout_calls", "infill_calls", "refinement_calls"))
                if min(scouts, infill, refinement) < 0 or not 0 < physical <= budget or physical != scouts + infill + refinement:
                    raise ValueError("invalid callback ledger")
                cfg = CANDIDATES.get(route)
                if cfg:
                    reserve = cfg["k"] * cfg["r"]
                    if scouts != budget - reserve or refinement > reserve or infill > (cfg["k"] - 1) * cfg["r"]:
                        raise ValueError("candidate stage counts exceed their reservations")
                    if infill and cfg["spare"] == "expire":
                        raise ValueError("unexpected infill callbacks")
                else:
                    reserve = 12 if route == "single12" else 48
                    if scouts != budget - reserve or (route in ("single12", "scipy_bounded") and infill):
                        raise ValueError("control stage counts contradict its allocation")
                if not all(math.isfinite(v) for v in (x, fun, gap)) or not bounds[0] <= x <= bounds[1]:
                    raise ValueError("nonfinite or out-of-bounds result")
                recalculated = (function(x) - minimum) / scale
                recorded = (fun - minimum) / scale
                if min(gap, recorded, recalculated) < -1e-11:
                    raise ValueError("value below the known minimum")
                if not (math.isclose(gap, recorded, rel_tol=1e-11, abs_tol=1e-11)
                        and math.isclose(gap, recalculated, rel_tol=1e-11, abs_tol=1e-11)):
                    raise ValueError("recorded gap disagrees with objective or normalization")
                cell[:] = max(0.0, gap), physical, scouts, infill, refinement
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"invalid CSV row {number}: {exc}") from exc
    missing = np.isnan(data[..., 0])
    if missing.any():
        b, c, r = np.argwhere(missing)[0]
        raise ValueError(f"{int(missing.sum())} missing trials, first {(int(b), design[c], routes[r])}")
    return data


def cell_weights(design):
    sizes = Counter(f for f, _, _ in design)
    divisor = math.lcm(*sizes.values())
    return np.array([divisor // sizes[f] for f, _, _ in design], dtype=np.int64)


def metrics(data, weights, routes):
    """Every row of data is one block. Weights sum to the same mass per family."""
    n_blocks, n_cells = data.shape[:2]
    gaps = data[..., 0]
    target = gaps <= 0.01
    denom = int(weights.sum()) * n_blocks
    def average(values):
        return (values.sum(axis=0) * weights[:, None]).sum(axis=0) / denom
    means = {"target_rate": average(target), "strict_rate": average(gaps <= 0.001),
             "mean_capped_gap": average(np.minimum(1.0, gaps))}
    for i, name in enumerate(("physical_calls", "scout_calls", "infill_calls", "refinement_calls"), 1):
        means["mean_" + name] = average(data[..., i])
    return {r: {"rows": n_blocks * n_cells, "target_hits": int(target[:, :, i].sum()),
                **{k: float(a[i]) for k, a in means.items()}} for i, r in enumerate(routes)}


def factor_contrasts(summary):
    """Match each nonreference setting to its available reference at identical other knobs."""
    lookup = {tuple(cfg[k] for k in FACTORS): name for name, cfg in CANDIDATES.items()}
    contrasts = {}
    for field, reference in FACTORS.items():
        levels = sorted({cfg[field] for cfg in CANDIDATES.values()} - {reference})
        effects = []
        for level in levels:
            pairs = []
            for name, cfg in CANDIDATES.items():
                if cfg[field] != level:
                    continue
                reference_key = tuple(reference if k == field else cfg[k] for k in FACTORS)
                baseline = lookup.get(reference_key)
                if baseline is not None:
                    pairs.append((name, baseline))
            delta = np.array([summary[a]["target_rate"] - summary[b]["target_rate"] for a, b in pairs])
            effects.append({"level": level, "candidate_pairs": len(pairs), "mean_gain": float(delta.mean()),
                            "smallest_pair_gain": float(delta.min()), "largest_pair_gain": float(delta.max()),
                            "positive": int((delta > 0).sum()), "tied": int((delta == 0).sum()),
                            "negative": int((delta < 0).sum())})
        contrasts[field] = {"reference": reference, "effects": effects}
    return contrasts


def assess(stage, data, design, weights, comparators):
    # Route zero is the fixed winner. Integer weights retain exact thresholds.
    success = (data[..., 0] <= 0.01).astype(np.int64)
    n, n_cells = success.shape[:2]
    difference = success[:, :, :1] - success[:, :, 1:]
    by_block = (difference * weights[None, :, None]).sum(axis=1)
    unit = int(weights.sum())
    gains = [Fraction(int(v), n * unit) for v in by_block.sum(axis=0)]
    families = sorted({c[0] for c in design})
    family_ids = {f: [i for i, c in enumerate(design) if c[0] == f] for f in families}
    unit_counts = np.stack([by_block, *(difference[:, ids, :].sum(axis=1) for ids in family_ids.values())], axis=1)
    denominators = n * np.array([unit, *(len(ids) for ids in family_ids.values())])
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty((BOOT_REPEATS, len(families)+1, len(comparators)))
    for start in range(0, BOOT_REPEATS, 100):
        batch = min(100, BOOT_REPEATS - start)
        ids = rng.integers(0, n, size=(batch, n))
        draws[start:start+batch] = unit_counts[ids].sum(axis=1) / denominators[None, :, None]
    intervals = np.quantile(draws, [0.025, 0.975], axis=0, method="linear")
    exact, paired = {}, {}
    for j, control in enumerate(comparators):
        family_gains = {}
        for f, ids in family_ids.items():
            family_gains[f] = Fraction(int(difference[:, ids, j].sum()), n * len(ids))
        exact[control] = family_gains
        per_cell = difference[:, :, j].sum(axis=0)
        minimum = int(per_cell.min())
        paired[control] = {
            "gain": float(gains[j]), "percentile_ci95": intervals[:, 0, j].tolist(),
            "family_gains": {k: float(v) for k, v in family_gains.items()},
            "family_ci95": {f: intervals[:, i+1, j].tolist() for i, f in enumerate(families)},
            "worst_cell_gain": minimum / n,
            "worst_cells": [list(design[i]) for i in range(n_cells) if per_cell[i] == minimum],
            "blocks_positive": int((by_block[:, j] > 0).sum()), "blocks_tied": int((by_block[:, j] == 0).sum()),
            "blocks_negative": int((by_block[:, j] < 0).sum())}
    if stage == "neighbors":
        return paired, None
    checks = {"lower_ci_above_zero_vs_prev_infill": bool(intervals[0, 0, 0] > 0)}
    if stage == "confirm":
        cost = data[:, :, 0, 1] - data[:, :, 1, 1]
        checks.update(gain_at_least_0_01_vs_prev_infill=gains[0] >= Fraction(1, 100),
                      every_family_at_least_minus_0_02_vs_prev_infill=min(exact["prev_infill"].values()) >= Fraction(-2, 100),
                      rate_at_least_prev_combined=gains[1] >= 0,
                      physical_at_most_prev_infill_plus_one=int((cost * weights[None, :]).sum()) <= n * unit)
    else:
        checks["every_family_at_least_minus_0_05_vs_prev_infill"] = min(exact["prev_infill"].values()) >= Fraction(-5, 100)
    return paired, {"passed": all(checks.values()), "checks": checks}


def analyze(stage, path, selection):
    candidates = eligible(stage, selection)
    routes = [*candidates, *CONTROLS]
    design = list(map(tuple, cells(stage)))
    data = load(stage, path, routes, design)
    weight = cell_weights(design)
    summary = metrics(data, weight, routes)
    strata = {}
    for f in sorted({c[0] for c in design}):
        ids = [i for i, c in enumerate(design) if c[0] == f]
        strata[f] = metrics(data[:, ids], weight[ids], routes)
    by_cell = [{"family": f, "width": w, "budget": b, "routes": metrics(data[:, i:i+1], weight[i:i+1], routes)}
               for i, (f, w, b) in enumerate(design)]
    result = {"stage": stage, "blocks": SIZES[stage], "rows": math.prod(data.shape[:3]),
              "raw_sha256": sha256(path), "selection_sha256": sha256(selection) if selection else None,
              "cost_total": int(data[..., 1].sum()), "candidates": candidates, "weighting": "equal blocks and families; equal cells within family",
              "global": summary, "families": strata, "cells": by_cell, "comparisons": {}, "gate": None}
    if stage in ("screen", "race"):
        ranking = rank(summary, candidates)
        result["ranking"] = ranking
        if stage == "screen":
            result.update(shortlist=shortlist(ranking), factor_contrasts=factor_contrasts(summary))
        else:
            result["winner"] = ranking[0]
    else:
        result["winner"] = candidates[0]
        result["bootstrap"] = {"unit": "paired block", "repeats": BOOT_REPEATS, "seed": BOOT_SEED,
                               "interval": "percentile 95%", "method": "linear"}
        result["comparisons"], result["gate"] = assess(stage, data, design, weight, routes[1:])
        if stage == "neighbors":
            result.update(neighbors=candidates[1:], diagnostic="one-factor comparisons on independent blocks; unadjusted intervals")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=SIZES)
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--selection", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error(f"output already exists: {args.output}")
    result = analyze(args.stage, args.raw, args.selection)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
