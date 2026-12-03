"""Prospective physical-cost sensitivity of the frozen development winner.

For all 256 confirmation blocks, cross all four families, three widths, budgets
512 and 1024, and seeds 17 and 41. Give the winner a logical cap equal to the
smaller observed physical cost of compact and scout50 on that very cell/seed.
Re-run even identical caps and deterministic routes; retain the original
control outcomes. Summarize winner-minus-control success (gap <= 0.01) with
5,000 paired block bootstrap draws, RNG seed 2026120411, linear percentile
intervals. This sensitivity is descriptive regardless of the main gate.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import product
import json
import math
import os
from pathlib import Path
import sys

for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[env_key] = "1"

# A spawned worker inherits routes.py's repo-root import path. Prefer local analysis.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import (BLOCK_COUNTS, BOOT_REPEATS, BOOT_SEED, CONTROLS, SOLVER_SEEDS, TARGET,
                     comparisons, file_hash, load_panel, read_winner, validate_result)
from panel import BOUNDS, FAMILIES, SPLIT_SEEDS, WIDTHS, make_blocks, make_objective
from routes import run_route
import numpy as np

CONTROL_NAMES = ("compact", "scout50")
NOMINAL = (512, 1024)
N_BLOCKS = BLOCK_COUNTS["holdout"]
WITHIN_BLOCK = tuple(product(FAMILIES, WIDTHS, NOMINAL, SOLVER_SEEDS))


def original_controls(path):
    by_block = [defaultdict(dict) for _ in range(N_BLOCKS)]
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["route"] in CONTROL_NAMES and row["budget"] in NOMINAL:
                cell = tuple(row[k] for k in ("family", "width", "budget", "seed"))
                pair = by_block[row["block"]][cell]
                if row["route"] in pair:
                    raise ValueError("duplicate original control")
                pair[row["route"]] = {k: row[k] for k in ("x", "fun", "physical", "logical", "cache_hits")}
                pair[row["route"]]["gap"] = row["fun"] + 1.0
    for cells in by_block:
        if set(cells) != set(WITHIN_BLOCK) or any(set(p) != set(CONTROL_NAMES) for p in cells.values()):
            raise ValueError("incomplete physical-cost control pairs")
    return by_block


def run_block(job):
    params, winner, pairs = job
    rows = []
    for (family, width, nominal, seed), controls in sorted(pairs.items()):
        objective = make_objective(params, family, width)
        cap = min(c["physical"] for c in controls.values())
        row = dict(block=params["id"], split="holdout", family=family, width=width,
                   original_budget=nominal, seed=seed, cap=cap, winner=winner, controls=controls)
        observed, calls = math.inf, 0
        def counted(x):
            nonlocal observed, calls
            if not BOUNDS[0] <= x <= BOUNDS[1] or calls >= cap:
                raise ValueError("winner exceeded physical cap or bounds")
            calls += 1
            y = objective(x)
            observed = min(observed, y)
            return y
        try:
            result = run_route(winner, counted, BOUNDS, cap, seed)
            gap, _, _ = validate_result(dict(result, route=winner, budget=cap), objective)
            if (calls != result["physical"] or result["fun"] != observed
                    or objective(result["x"]) != observed):
                raise ValueError("winner disagrees with the independently counted objective")
            row.update(result, gap=gap)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(dict(row, external_calls=calls))
    return rows


def summarize(rows, samples):
    blocks = np.array([r["block"] for r in rows])
    counts = np.bincount(blocks, minlength=N_BLOCKS)
    if not np.all(counts == counts[0]) or counts[0] == 0:
        raise ValueError("unequal or missing block coverage")
    outcomes = {"winner": rows, **{c: [r["controls"][c] for r in rows] for c in CONTROL_NAMES}}
    measures, indicators = {}, {}
    for label, group in outcomes.items():
        gaps = np.array([r["gap"] for r in group])
        hits = gaps <= TARGET
        physical = [r["physical"] for r in group]
        measures[label] = dict(target_hits=int(hits.sum()), target_rate=float(hits.mean()),
                               mean_gap=float(gaps.mean()), mean_capped_gap=float(np.minimum(gaps, 1.0).mean()),
                               mean_logical=float(np.mean([r["logical"] for r in group])),
                               mean_physical=float(np.mean(physical)),
                               physical_range=[min(physical), max(physical)])
        indicators[label] = hits.astype(int)
    differences = {}
    for control in CONTROL_NAMES:
        delta = indicators["winner"] - indicators[control]
        block_means = np.bincount(blocks, weights=delta, minlength=N_BLOCKS) / counts
        bootstrap = block_means[samples].mean(axis=1)
        differences[control] = dict(gain=float(delta.mean()),
                                    percentile_ci95=np.quantile(bootstrap, [0.025, 0.975],
                                                                method="linear").tolist(),
                                    mean_physical_difference=measures["winner"]["mean_physical"]
                                                             - measures[control]["mean_physical"])
    caps = [r["cap"] for r in rows]
    return dict(rows=len(rows), blocks=N_BLOCKS, cap_range=[min(caps), max(caps)], mean_cap=float(np.mean(caps)),
                outcomes=measures, winner_minus_control=differences)


def run(args):
    paths = (args.holdout, args.selection, args.raw, args.summary)
    if len({p.resolve() for p in paths}) != len(paths) or args.raw.exists() or args.summary.exists():
        raise ValueError("inputs and unused outputs must all have distinct paths")
    if args.workers < 1:
        raise ValueError("workers must be positive")
    winner = read_winner(args.selection)
    holdout_hash, selection_hash = file_hash(args.holdout), file_hash(args.selection)
    meta = args.holdout.with_name(args.holdout.name + ".meta.json")
    if meta.is_file():
        audit = json.loads(meta.read_text())
        if (audit["selection_sha256"] != selection_hash or audit["raw_sha256"] != holdout_hash
                or audit["split"] != "holdout" or audit["errors"] != 0):
            raise ValueError("archived holdout metadata does not match the supplied inputs")
    # Validate the entire original confirmation split, including the original winner.
    names = tuple(dict.fromkeys((winner, *CONTROLS)))
    cells, original = load_panel(args.holdout, "holdout", names)
    _, gate = comparisons(original, cells, FAMILIES, winner)
    controls = original_controls(args.holdout)
    blocks = make_blocks("holdout", N_BLOCKS)
    if file_hash(args.holdout) != holdout_hash or file_hash(args.selection) != selection_hash:
        raise RuntimeError("an input changed during validation")

    rows = []
    with args.raw.open("xb") as binary:
        with gzip.GzipFile(filename="", fileobj=binary, mode="wb", mtime=0, compresslevel=3) as stream:
            jobs = ((block, winner, controls[block["id"]]) for block in blocks)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for n, result in enumerate(pool.map(run_block, jobs), 1):
                    for row in result:
                        stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
                    rows.extend(result)
                    if n % 32 == 0:
                        print(f"{n}/{N_BLOCKS} blocks, {len(rows)} reruns", flush=True)
    keys = {(r["block"], r["family"], r["width"], r["original_budget"], r["seed"]) for r in rows}
    complete = {(b, *cell) for b in range(N_BLOCKS) for cell in WITHIN_BLOCK}
    if keys != complete or len(rows) != len(complete) or any("error" in r for r in rows):
        raise RuntimeError("errors or incomplete reruns; inspect raw output")
    sample = np.random.default_rng(BOOT_SEED).integers(0, N_BLOCKS, size=(BOOT_REPEATS, N_BLOCKS))
    strata = defaultdict(list)
    for r in rows:
        strata[(r["family"], r["width"], r["original_budget"])].append(r)
    summary = dict(
        split="holdout", descriptive=True, main_holdout_gate=gate, winner=winner,
        target_gap=TARGET, solver_seeds=SOLVER_SEEDS, holdout_generator_seed=SPLIT_SEEDS["holdout"],
        bootstrap=dict(unit="paired block", draws=BOOT_REPEATS, seed=BOOT_SEED,
                       interval="percentile", quantile_method="linear"),
        holdout_sha256=holdout_hash, selection_sha256=selection_hash,
        driver_sha256=file_hash(Path(__file__)), raw_sha256=file_hash(args.raw), workers=args.workers,
        overall=summarize(rows, sample),
        strata=[dict(family=f, width=w, original_budget=b, **summarize(items, sample))
                for (f, w, b), items in sorted(strata.items())])
    with args.summary.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("holdout", "selection", "raw", "summary"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
