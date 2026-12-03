"""Paired, fixed-budget pilot of three scout strategies on narrow-well problems."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import gzip
import hashlib
import io
from itertools import product
import json
import math
from pathlib import Path
import platform
import random
import statistics
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.adaptive_scout.solver import run_scout
from experiments.strategy_sweep.panel import BOUNDS, make_objective
from spiral_refine_schedule import run_schedule

ARMS = ("uniform", "coverage", "adaptive")
FAMILIES = ("flat_needle", "hidden", "ripple_decoy", "asymmetric")
WIDTHS = (0.015, 0.06)
BUDGETS = (256, 512)
BLOCKS, PANEL_SEED = 128, 202612046301
BOOTSTRAPS, BOOT_SEED = 5000, 202612046302
PRIMARY, STRICT = 0.01, 0.001
COLUMNS = (
    "block", "family", "width", "budget", "arm", "x", "fun", "gap", "scout_gap", "after_infill_gap",
    "scout_nearest_center", "after_infill_nearest_center", "max_scout_gap", "max_infill_gap",
    "flat_scout_signal", "flat_after_infill_signal", "flat_final_signal", "physical", "logical",
    "cache_hits", "scout_calls", "infill_calls", "refinement_calls", "parabolic_calls", "anchor_calls",
    "evaluations_sha256", "trace_sha256", "error",
)


def make_blocks():
    # Same draw order and marginal laws as strategy_sweep/panel.py, fresh seed.
    rng = random.Random(PANEL_SEED)
    blocks = []
    for block_id in range(BLOCKS):
        radius = rng.uniform(1.0, 14.0)
        sign = rng.choice((-1, 1))
        blocks.append(dict(id=block_id, split="adaptive_scout_pilot", center=sign * radius,
                           narrow_side=rng.choice((-1, 1)), decoy_center=-sign * rng.uniform(1.5, 12.0),
                           decoy_scale=rng.uniform(0.75, 1.5), ripple_weight=rng.uniform(0.12, 0.26),
                           ripple_frequency=rng.uniform(4.0, 8.0),
                           smooth_frequencies=[rng.uniform(0.35, 0.75), rng.uniform(1.6, 2.8), rng.uniform(5, 8)]))
    if len({b["center"] for b in blocks}) != BLOCKS:
        raise ValueError("duplicated center coordinate")
    return blocks


def measured(arm, objective, budget, *, capture=False, reference=False):
    paid = []

    def callback(x):
        if not BOUNDS[0] <= x <= BOUNDS[1] or len(paid) >= budget:
            raise ValueError("out of bounds or over budget")
        value = objective(x)
        if not math.isfinite(value):
            raise ValueError("non-finite value")
        paid.append((x, value))
        return value

    if reference:
        result = run_schedule("p12-interleave", callback, BOUNDS, budget)
    else:
        result = run_scout(arm, callback, BOUNDS, budget, capture=capture)

    physical = len(paid)
    scout = result["scout_calls"]
    local_start = scout + result["infill_calls"]
    if not (physical == result["physical"] == result["logical"] <= budget and result["cache_hits"] == 0
            and scout == budget - 48 and physical == local_start + result["refinement_calls"]
            and result["refinement_calls"] == result["parabolic_calls"] + result["anchor_calls"]):
        raise ValueError("ledger mismatch")
    best_x, best = min(paid, key=lambda xy: xy[1])
    if struct.pack(">dd", best_x, best) != struct.pack(">dd", result["x"], result["fun"]):
        raise ValueError("returned value differs from first best paid point")
    if best < -1.0 - 1e-11 or min(v for _, v in paid[:scout]) != result["scout_best"]:
        raise ValueError("invalid scorer optimum or scout best")
    if not reference:
        if min(v for _, v in paid[:local_start]) != result["infill_best"]:
            raise ValueError("invalid infill best")
        for name in ("trace_sha256", "evaluations_sha256"):
            if len(result[name]) != 64 or len(bytes.fromhex(result[name])) != 32:
                raise ValueError("invalid SHA-256")
    return result, paid


def measure_block(block):
    rows, examples, audit_calls = [], {}, 0
    for family, width, budget in product(FAMILIES, WIDTHS, BUDGETS):
        objective = make_objective(block, family, width)
        exemplar = (block["id"], family, width, budget) == (0, FAMILIES[0], WIDTHS[0], BUDGETS[0])
        for arm in ARMS:
            row = dict(block=block["id"], family=family, width=width, budget=budget, arm=arm, error="")
            try:
                result, paid = measured(arm, objective, budget, capture=exemplar)
                scout = paid[:result["scout_calls"]]
                infill = paid[:len(scout) + result["infill_calls"]]
                center = block["center"]
                row.update({k: result[k] for k in COLUMNS if k in result})
                row.update(gap=max(0.0, 1.0 + result["fun"]), scout_gap=max(0.0, 1.0 + result["scout_best"]),
                           after_infill_gap=max(0.0, 1.0 + result["infill_best"]),
                           scout_nearest_center=min(abs(x-center) for x, _ in scout),
                           after_infill_nearest_center=min(abs(x-center) for x, _ in infill))
                if family == "flat_needle":
                    row.update(flat_scout_signal=result["scout_best"] < 1.0,
                               flat_after_infill_signal=result["infill_best"] < 1.0,
                               flat_final_signal=result["fun"] < 1.0)
                if exemplar:
                    repeat, repaid = measured(arm, objective, budget)
                    audit_calls += len(repaid)
                    if repaid != paid or any(result[k] != repeat[k] for k in ("trace_sha256", "evaluations_sha256")):
                        raise ValueError("deterministic replay mismatch")
                    if arm == "uniform":
                        _reference, previous = measured(arm, objective, budget, reference=True)
                        audit_calls += len(previous)
                        if previous != paid:
                            raise ValueError("uniform incumbent transcript mismatch")
                    examples[arm] = dict(case={k: row[k] for k in ("block", "family", "width", "budget")},
                                         evaluations_sha256=result["evaluations_sha256"],
                                         trace_sha256=result["trace_sha256"], trace=result["trace"])
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows, examples, audit_calls


def metrics(rows):
    count = len(rows)
    scout_misses = [r for r in rows if r["scout_gap"] > PRIMARY]
    after_infill_misses = [r for r in rows if r["after_infill_gap"] > PRIMARY]
    out = dict(rows=count, primary_hits=sum(r["gap"] <= PRIMARY for r in rows),
               strict_hits=sum(r["gap"] <= STRICT for r in rows),
               mean_capped_gap=statistics.mean(min(1.0, r["gap"]) for r in rows),
               scout_primary_hits=count-len(scout_misses), after_infill_primary_hits=count-len(after_infill_misses),
               scout_misses_recovered_by_final=sum(r["gap"] <= PRIMARY for r in scout_misses),
               after_infill_misses_recovered_by_final=sum(r["gap"] <= PRIMARY for r in after_infill_misses))
    for key in ("physical", "scout_nearest_center", "after_infill_nearest_center", "max_scout_gap", "max_infill_gap"):
        out["mean_" + key] = statistics.mean(r[key] for r in rows)
    out["target_rate"], out["strict_rate"] = out["primary_hits"] / count, out["strict_hits"] / count
    flat = [r for r in rows if r["family"] == "flat_needle"]
    if flat:
        out["flat_needle"] = dict(rows=len(flat), scout_signal=sum(r["flat_scout_signal"] for r in flat),
                                  after_infill_signal=sum(r["flat_after_infill_signal"] for r in flat),
                                  final_signal=sum(r["flat_final_signal"] for r in flat),
                                  scout_signal_but_final_miss=sum(r["flat_scout_signal"] and r["gap"] > PRIMARY for r in flat),
                                  no_scout_signal_but_final_hit=sum(not r["flat_scout_signal"] and r["gap"] <= PRIMARY for r in flat))
    return out


def by_arm(rows):
    return {arm: metrics([r for r in rows if r["arm"] == arm]) for arm in ARMS}


def linear_quantile(sorted_data, level):
    pos = level * (len(sorted_data) - 1)
    i = int(pos)
    return sorted_data[i] + (pos - i) * (sorted_data[min(i + 1, len(sorted_data) - 1)] - sorted_data[i])


def paired(rows):
    hits = {(r["block"], r["family"], r["width"], r["budget"], r["arm"]): r["gap"] for r in rows}
    contrasts = list(product(ARMS[1:], (("primary", PRIMARY), ("strict", STRICT))))
    cells = list(product(FAMILIES, WIDTHS, BUDGETS))
    vectors = []
    for arm, (_, threshold) in contrasts:
        vectors.append([sum(int(hits[b, f, w, n, arm] <= threshold) - int(hits[b, f, w, n, "uniform"] <= threshold)
                            for f, w, n in cells) for b in range(BLOCKS)])
    rng = random.Random(BOOT_SEED)
    replicates = [[] for _ in contrasts]
    denom = len(cells) * BLOCKS
    for _ in range(BOOTSTRAPS):
        ids = [rng.randrange(BLOCKS) for _ in range(BLOCKS)]
        for v, sample in zip(vectors, replicates):
            sample.append(sum(v[i] for i in ids) / denom)
    result = {a: {} for a in ARMS[1:]}
    for (arm, (name, _)), v, sample in zip(contrasts, vectors, replicates):
        sample.sort()
        result[arm][name] = dict(gain=sum(v) / denom,
                                 ci95=[linear_quantile(sample, q) for q in (0.025, 0.975)])
    return result


@contextmanager
def gzip_text(path):
    with path.open("xb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as packed:
        with io.TextIOWrapper(packed, encoding="utf-8", newline="") as text:
            yield text


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def run(output, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    output.mkdir(parents=True, exist_ok=False)
    blocks = make_blocks()
    rows, examples, audit_calls = [], {}, 0
    with gzip_text(output / "trials.csv.gz") as raw, ProcessPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(raw, COLUMNS, lineterminator="\n")
        writer.writeheader()
        for batch, trace, cost in pool.map(measure_block, blocks):
            writer.writerows(batch)
            rows.extend(batch)
            examples.update(trace)
            audit_calls += cost
    with gzip_text(output / "exemplars.json.gz") as packed:
        json.dump(examples, packed, sort_keys=True, separators=(",", ":"), allow_nan=False)
    manifest = json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode()
    failures = [r for r in rows if r["error"]]
    sources = ("experiments/adaptive_scout/pilot.py", "experiments/adaptive_scout/solver.py",
               "experiments/strategy_sweep/panel.py", "spiral_refine.py", "spiral_refine_schedule.py")
    summary = dict(blocks=BLOCKS, panel_seed=PANEL_SEED, blocks_sha256=hashlib.sha256(manifest).hexdigest(),
                   rows=len(rows), errors=len(failures), error_examples=failures[:5],
                   audit_only_calls=audit_calls, bootstrap_draws=BOOTSTRAPS, bootstrap_seed=BOOT_SEED,
                   primary_contrast="adaptive minus uniform at normalized gap <= 0.01; coverage descriptive",
                   sources_sha256={s: checksum(ROOT / s) for s in sources}, python=platform.python_version(),
                   platform=platform.platform(), workers=workers, raw_sha256=checksum(output/"trials.csv.gz"),
                   exemplar_sha256=checksum(output/"exemplars.json.gz"))
    if not failures:
        if len(rows) != BLOCKS * len(FAMILIES) * len(WIDTHS) * len(BUDGETS) * len(ARMS) or set(examples) != set(ARMS):
            raise ValueError("incomplete dataset")
        summary.update(paid_objective_calls=sum(r["physical"] for r in rows), overall=by_arm(rows),
                       paired_vs_uniform=paired(rows))
        for name, values in (("family", FAMILIES), ("width", WIDTHS), ("budget", BUDGETS)):
            summary["by_" + name] = {str(v): by_arm([r for r in rows if r[name] == v]) for v in values}
        summary["cells"] = {f"{f}/{w}/{b}": by_arm([r for r in rows if (r["family"], r["width"], r["budget"]) == (f, w, b)])
                            for f, w, b in product(FAMILIES, WIDTHS, BUDGETS)}
    with (output / "summary.json").open("x") as target:
        json.dump(summary, target, indent=2, allow_nan=False)
        target.write("\n")
    print(f'{len(rows)} pilot trials, {len(failures)} errors; output in {output}', flush=True)
    if failures:
        raise RuntimeError(f"failed trials preserved in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for trial CSV, trace examples and summary")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
