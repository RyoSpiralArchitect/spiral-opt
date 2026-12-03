"""Measure and select paid parabolic-proposal schedules on independently drawn blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import struct
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
import cases
from analyze import cell_weights, metrics, sha256
from spiral_bracket import minimize_bracket_1d
from spiral_refine_schedule import SCHEDULES, run_schedule


STAGES = {"tune": (384, 202612046001), "check": (1024, 202612046002), "novel": (768, 202612046003)}
CONTROLS = ("anchor", "p12-free", "prev_infill")
BOOT_SEED = 202612046011
BOOT_REPEATS = 5000
COUNTS = ("physical", "scout_calls", "infill_calls", "refinement_calls",
          "parabolic_calls", "parabolic_improvements", "anchor_calls")
FIELDS = ("block", "family", "width", "budget", "schedule", "x", "fun", "gap", *COUNTS, "error")


def make_blocks(stage):
    n, seed = STAGES[stage]
    rng = random.Random(seed)
    blocks = []
    for i in range(n):
        radius = rng.uniform(1.0, 14.0)
        sign = rng.choice((-1, 1))
        block = dict(id=i, split="transfer" if stage == "novel" else "confirm",
                     center=sign*radius, narrow_side=rng.choice((-1, 1)),
                     decoy_center=-sign*rng.uniform(1.5, 12.0), decoy_scale=rng.uniform(0.75, 1.5),
                     ripple_weight=rng.uniform(0.12, 0.26), ripple_frequency=rng.uniform(4.0, 8.0),
                     smooth_frequencies=[rng.uniform(0.35, 0.75), rng.uniform(1.6, 2.8), rng.uniform(5.0, 8.0)])
        if stage == "novel":
            at_boundary = rng.random() < 0.25
            inward = rng.uniform(0.1, 1.75)
            block.update(edge_offset=0.0 if at_boundary else inward, chirp_rate=rng.uniform(0.08, 0.30),
                         coordinate_shift=rng.uniform(-20.0, 20.0), coordinate_scale=2**rng.uniform(-2.0, 2.0),
                         value_shift=rng.uniform(-4.0, 4.0), value_scale=2**rng.uniform(-3.0, 3.0))
        blocks.append(block)
    return blocks


def panel_metadata(stage):
    prior = {s: cases.make_blocks(s) for s in cases.SIZES}
    fresh = {s: make_blocks(s) for s in STAGES}
    sets = {**prior, **fresh}
    centers = [b["center"] for blocks in sets.values() for b in blocks]
    if len(set(centers)) != len(centers):
        raise ValueError("overlapping center within or across draw streams")
    hashes = {s: hashlib.sha256(json.dumps(bs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
              for s, bs in sets.items()}
    info = {"seed": STAGES[stage][1], "blocks_sha256": hashes[stage], "distinct_centers": len(centers),
            "stream_sizes": {s: len(bs) for s, bs in sets.items()}, "all_stream_block_hashes": hashes}
    return fresh[stage], info


def choose(global_scores):
    if set(global_scores) != set(SCHEDULES) | {"prev_infill"}:
        raise ValueError("tuning scores do not contain all schedules and the reference")
    n = global_scores["anchor"]["weight_denominator"]
    anchor = global_scores["anchor"]["strict_units"]
    eligible = [s for s in SCHEDULES if 400 * (global_scores[s]["strict_units"] - anchor) >= -n]
    return sorted(eligible, key=lambda s: (-global_scores[s]["target_units"],
                                           -global_scores[s]["strict_units"],
                                           global_scores[s]["cost_units"], s))


def names_for(stage, selection):
    if stage == "tune":
        if selection:
            raise ValueError("tune takes no selection")
        return [*SCHEDULES, "prev_infill"]
    if not selection:
        raise ValueError("verification requires the committed tune JSON")
    saved = json.loads(selection.read_text())
    if saved["stage"] != "tune" or saved["errors"] or saved["blocks"] != STAGES["tune"][0]:
        raise ValueError("invalid tuning selection")
    winner = choose(saved["global"])[0]
    if saved["winner"] != winner:
        raise ValueError("saved selection contradicts its scores")
    return list(dict.fromkeys([winner, *CONTROLS]))


def measure(job):
    block, design, names = job
    rows = []
    for family, width, budget in design:
        objective, bounds, minimum, scale = cases.make_case(block, family, width)
        for name in names:
            calls, best, best_x = 0, math.inf, None

            def counted(x):
                nonlocal calls, best, best_x
                if not bounds[0] <= x <= bounds[1] or calls >= budget:
                    raise ValueError("out-of-bounds request or exhausted budget")
                calls += 1
                y = objective(x)
                if not math.isfinite(y):
                    raise ValueError("nonfinite objective")
                if y < best:
                    best, best_x = y, x
                return y

            prefix = (block["id"], family, width, budget, name)
            try:
                if name == "prev_infill":
                    result = minimize_bracket_1d(counted, bounds, budget, recycle=True, anchored=False)
                    result.update(parabolic_calls=0, parabolic_improvements=0, anchor_calls=0)
                else:
                    result = run_schedule(name, counted, bounds, budget)
                x, fun = result["x"], result["fun"]
                counts = tuple(result[k] for k in COUNTS)
                physical, scouts, infill, refinement, parabolic, improved, anchored = counts
                if not all(type(z) is int and z >= 0 for z in counts):
                    raise ValueError("invalid stage count")
                if not (calls == physical == result["logical"] == scouts + infill + refinement <= budget
                        and scouts == budget - 48 and improved <= parabolic and result["cache_hits"] == 0):
                    raise ValueError("external or phase accounting disagreement")
                if name != "prev_infill" and parabolic + anchored != refinement:
                    raise ValueError("local probe accounting disagreement")
                if struct.pack(">dd", best_x, best) != struct.pack(">dd", x, fun) or objective(x) != fun:
                    raise ValueError("result differs from first best paid observation")
                gap = (fun - minimum) / scale
                if not math.isfinite(gap) or gap < -1e-11:
                    raise ValueError("invalid normalized gap")
                rows.append((*prefix, x, fun, max(0.0, gap), *counts, ""))
            except Exception as exc:
                rows.append((*prefix, "", "", "", calls, *([""] * (len(COUNTS) - 1)), f"{type(exc).__name__}: {exc}"))
    return rows


def scores(data, weights, names):
    # Shape is block, cell, schedule, measurement. Integer units preserve exact thresholds.
    out = metrics(data, weights, names)
    denom = int(weights.sum()) * data.shape[0]
    for i, name in enumerate(names):
        gap = data[:, :, i, 0]
        strict, target = gap <= 0.001, gap <= 0.01
        r = out[name]
        r.update(weight_denominator=denom, strict_hits=int(strict.sum()),
                 target_units=int((target.sum(axis=0) * weights).sum()),
                 strict_units=int((strict.sum(axis=0) * weights).sum()),
                 cost_units=int((data[:, :, i, 1].sum(axis=0) * weights).sum()))
        for j, field in enumerate(COUNTS, 1):
            values = data[:, :, i, j]
            r["total_" + field] = int(values.sum())
            if j >= 5:
                r["mean_" + field] = float((values.sum(axis=0) * weights).sum() / denom)
    return out


def compare(stage, data, weights, names, global_scores):
    winner = names[0]
    n = data.shape[0]
    denom = n * int(weights.sum())
    gaps = data[..., 0]
    # Columns are primary and strict targets, followed by the control dimension.
    by_block = np.empty((n, 2, len(CONTROLS)), dtype=np.int64)
    for i, threshold in enumerate((0.01, 0.001)):
        weighted = ((gaps <= threshold) * weights[None, :, None]).sum(axis=1)
        by_block[:, i, :] = weighted[:, :1] - weighted[:, [names.index(c) for c in CONTROLS]]
    differences = by_block.sum(axis=0)
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty((BOOT_REPEATS, 2, len(CONTROLS)))
    for start in range(0, BOOT_REPEATS, 100):
        size = min(100, BOOT_REPEATS - start)
        ids = rng.integers(0, n, size=(size, n))
        draws[start:start+size] = by_block[ids].sum(axis=1) / denom
    ci = np.quantile(draws, [0.025, 0.975], axis=0, method="linear")
    paired = {c: {level: {"gain": float(differences[i, j] / denom), "percentile_ci95": ci[:, i, j].tolist()}
                  for i, level in enumerate(("primary", "strict"))} for j, c in enumerate(CONTROLS)}
    anchor, unlimited, base = range(3)
    if stage == "check":
        checks = {
            "primary_within_0_0025_of_unlimited": 400 * differences[0, unlimited] >= -denom,
            "strict_gain_at_least_0_01_vs_unlimited": 100 * differences[1, unlimited] >= denom,
            "strict_lower_ci_above_zero_vs_unlimited": ci[0, 1, unlimited] > 0,
            "strict_within_0_0025_of_anchor": 400 * differences[1, anchor] >= -denom,
            "primary_gain_at_least_0_01_vs_prev_infill": 100 * differences[0, base] >= denom,
            "primary_lower_ci_above_zero_vs_prev_infill": ci[0, 0, base] > 0,
            "cost_at_most_prev_infill_plus_one": global_scores[winner]["cost_units"] <= global_scores["prev_infill"]["cost_units"] + denom,
        }
    else:
        checks = {"primary_within_0_01_of_unlimited": 100 * differences[0, unlimited] >= -denom,
                  "strict_within_0_01_of_anchor": 100 * differences[1, anchor] >= -denom}
    checks = {k: bool(v) for k, v in checks.items()}
    return paired, {"passed": all(checks.values()), "checks": checks}


def run(args):
    if args.raw.exists() or args.summary.exists() or args.raw.resolve() == args.summary.resolve():
        raise ValueError("provide two distinct, unused output paths")
    if args.workers < 1:
        raise ValueError("workers must be positive")
    stage = args.stage
    names = names_for(stage, args.selection)
    blocks, generation = panel_metadata(stage)
    design = cases.cells("transfer" if stage == "novel" else "confirm")
    weights = cell_weights(design)
    data = np.empty((len(blocks), len(design), len(names), 1 + len(COUNTS)))
    ci = {c: i for i, c in enumerate(design)}
    ri = {r: i for i, r in enumerate(names)}
    seen = np.zeros(data.shape[:3], dtype=bool)
    sources = [Path(__file__), HERE / "PRECISION_PROTOCOL.md", HERE / "cases.py", HERE / "analyze.py",
               ROOT / "spiral_refine_schedule.py", ROOT / "spiral_refine.py", ROOT / "spiral_bracket.py",
               HERE.parent / "strategy_sweep" / "panel.py"]
    source_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    total, errors, paid_callbacks = 0, 0, 0
    examples = []
    jobs = ((b, design, names) for b in blocks)
    with args.raw.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=3, mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf8", newline="") as text:
            writer = csv.writer(text)
            writer.writerow(FIELDS)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for rows in pool.map(measure, jobs, chunksize=1):
                    for row in rows:
                        writer.writerow(row)
                        block, family, width, budget, name = row[:5]
                        key = (block, ci[family, width, budget], ri[name])
                        if seen[key]:
                            raise ValueError("duplicate raw result")
                        seen[key] = True
                        total += 1
                        paid_callbacks += row[8]
                        if row[-1]:
                            errors += 1
                            if len(examples) < 10:
                                examples.append([*row[:5], row[-1]])
                        else:
                            data[key] = row[7:-1]
    if not seen.all():
        raise ValueError("incomplete trial design")
    result = dict(stage=stage, blocks=len(blocks), rows=total, schedules=names, errors=errors,
                  error_examples=examples, cost_total=paid_callbacks, generation=generation,
                  source_sha256=source_hashes, selection_sha256=sha256(args.selection) if args.selection else None,
                  raw_sha256=sha256(args.raw), workers=args.workers,
                  environment={"python": platform.python_version(), "numpy": np.__version__,
                               "system": platform.system(), "architecture": platform.machine()},
                  targets={"primary": 0.01, "strict": 0.001}, weighting="equal families and blocks; equal cells within family")
    if errors:
        result["gate"] = {"passed": False, "reason": "measurement failures"}
    else:
        summary = scores(data, weights, names)
        families = {}
        for f in sorted({c[0] for c in design}):
            ids = [i for i, c in enumerate(design) if c[0] == f]
            families[f] = scores(data[:, ids], weights[ids], names)
        result.update(families=families, cells=[dict(family=f, width=w, budget=b,
                      schedules=scores(data[:, i:i+1], weights[i:i+1], names)) for i, (f, w, b) in enumerate(design)])
        result["global"] = summary
        if stage == "tune":
            eligible = choose(summary)
            result.update(winner=eligible[0], eligible_ranking=eligible, gate=None)
        else:
            comparisons, gate = compare(stage, data, weights, names, summary)
            result.update(winner=names[0], comparisons=comparisons, gate=gate,
                          bootstrap={"unit": "paired block", "seed": BOOT_SEED, "repeats": BOOT_REPEATS,
                                     "interval": "percentile 95%", "method": "linear"})
    with args.summary.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(f"{stage}: {total} rows, {errors} errors, {paid_callbacks} paid callbacks", flush=True)
    if errors:
        raise RuntimeError("measurement failures retained in raw data and summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("raw", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args())
