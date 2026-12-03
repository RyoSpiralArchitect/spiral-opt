"""Independent confirmation of a fixed widest-interval scout on fresh paired blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
import random
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.adaptive_scout import pilot

ARMS = ("uniform", "coverage")
BLOCKS, PANEL_SEED = 1024, 202612046303
BOOTSTRAPS, BOOT_SEED = 5000, 202612046304
CELLS = tuple(product(pilot.FAMILIES, pilot.WIDTHS, pilot.BUDGETS))
PAIR = struct.Struct(">dd")


def make_blocks():
    rng = random.Random(PANEL_SEED)
    blocks = []
    for i in range(BLOCKS):
        radius = rng.uniform(1, 14)
        sign = rng.choice((-1, 1))
        blocks.append(dict(id=i, split="adaptive_scout_confirm", center=sign*radius,
                           narrow_side=rng.choice((-1, 1)), decoy_center=-sign*rng.uniform(1.5, 12),
                           decoy_scale=rng.uniform(.75, 1.5), ripple_weight=rng.uniform(.12, .26),
                           ripple_frequency=rng.uniform(4, 8),
                           smooth_frequencies=[rng.uniform(.35, .75), rng.uniform(1.6, 2.8),
                                               rng.uniform(5, 8)]))
    centers = {b["center"] for b in blocks}
    if len(centers) != BLOCKS or centers.intersection(b["center"] for b in pilot.make_blocks()):
        raise ValueError("confirmation and pilot centers must be unique")
    return blocks


def measure_block(block):
    rows = []
    for family, width, budget in CELLS:
        objective = pilot.make_objective(block, family, width)
        for arm in ARMS:
            row = dict(block=block["id"], family=family, width=width, budget=budget, arm=arm, error="")
            external = 0

            def counted(x):
                nonlocal external
                external += 1
                return objective(x)

            try:
                result, paid = pilot.measured(arm, counted, budget)
                digest = hashlib.sha256()
                for x, y in paid:
                    digest.update(PAIR.pack(x, y))
                if external != result["physical"] or result["evaluations_sha256"] != digest.hexdigest():
                    raise ValueError("independent evaluation count or trace mismatch")
                row.update({k: result[k] for k in pilot.COLUMNS if k in result})
                scout = paid[:result["scout_calls"]]
                through_infill = paid[:len(scout) + result["infill_calls"]]
                center = block["center"]
                row.update(gap=max(0.0, 1.0 + result["fun"]),
                           scout_gap=max(0.0, 1.0 + result["scout_best"]),
                           after_infill_gap=max(0.0, 1.0 + result["infill_best"]),
                           scout_nearest_center=min(abs(x-center) for x, _ in scout),
                           after_infill_nearest_center=min(abs(x-center) for x, _ in through_infill))
                if family == "flat_needle":
                    row.update(flat_scout_signal=result["scout_best"] < 1.0,
                               flat_after_infill_signal=result["infill_best"] < 1.0,
                               flat_final_signal=result["fun"] < 1.0)
            except Exception as exc:
                row.update(physical=external, error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
    return rows


def by_arm(rows):
    return {arm: pilot.metrics([r for r in rows if r["arm"] == arm]) for arm in ARMS}


def analyze(rows):
    index = {(r["block"], r["family"], r["width"], r["budget"], r["arm"]): r for r in rows}
    if len(index) != len(rows) or len(rows) != BLOCKS * len(CELLS) * len(ARMS):
        raise ValueError("duplicate or missing observations")
    paired_cost_mismatches = 0
    thresholds = dict(primary=pilot.PRIMARY, strict=pilot.STRICT)
    differences = {name: [] for name in thresholds}
    for b in range(BLOCKS):
        totals = {name: 0 for name in thresholds}
        for f, w, n in CELLS:
            controls, coverage = [index[b, f, w, n, arm] for arm in ARMS]
            paired_cost_mismatches += controls["physical"] != coverage["physical"]
            for name, level in thresholds.items():
                totals[name] += int(coverage["gap"] <= level) - int(controls["gap"] <= level)
        for name, total in totals.items():
            differences[name].append(total)

    denom = BLOCKS * len(CELLS)
    rng = random.Random(BOOT_SEED)
    samples = {k: [] for k in thresholds}
    for _ in range(BOOTSTRAPS):
        ids = [rng.randrange(BLOCKS) for _ in range(BLOCKS)]
        for k, diffs in differences.items():
            samples[k].append(sum(diffs[i] for i in ids) / denom)
    paired = {}
    for k, sampled in samples.items():
        sampled.sort()
        paired[k] = dict(gain=sum(differences[k]) / denom,
                         ci95=[pilot.linear_quantile(sampled, p) for p in (.025, .975)])
    equal = paired_cost_mismatches == 0
    checks = dict(primary_gain_at_least_one_point=100 * sum(differences["primary"]) >= denom,
                  paired_lower_above_zero=paired["primary"]["ci95"][0] > 0,
                  equal_physical_each_case=equal)
    summary = dict(paired_cost_mismatches=paired_cost_mismatches, equal_physical_per_case=equal,
                   gate=dict(passed=all(checks.values()), checks=checks), overall=by_arm(rows),
                   paired_vs_uniform={"coverage": paired})
    for key, levels in (("family", pilot.FAMILIES), ("width", pilot.WIDTHS), ("budget", pilot.BUDGETS)):
        summary["by_" + key] = {str(level): by_arm([r for r in rows if r[key] == level]) for level in levels}
    summary["cells"] = {f"{f}/{w}/{n}": by_arm([r for r in rows if (r["family"], r["width"], r["budget"]) == (f, w, n)])
                        for f, w, n in CELLS}
    return summary


def run(output, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    blocks = make_blocks()
    output.mkdir(parents=True, exist_ok=False)
    raw = output / "trials.csv.gz"
    rows = []
    with pilot.gzip_text(raw) as stream, ProcessPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(stream, pilot.COLUMNS, lineterminator="\n")
        writer.writeheader()
        for batch in pool.map(measure_block, blocks):
            writer.writerows(batch)
            rows.extend(batch)
    failures = [r for r in rows if r["error"]]
    sources = ("experiments/adaptive_scout/confirm.py", "experiments/adaptive_scout/pilot.py",
               "experiments/adaptive_scout/solver.py", "experiments/strategy_sweep/panel.py",
               "spiral_refine.py", "spiral_refine_schedule.py")
    manifest = json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode()
    summary = dict(blocks=BLOCKS, panel_seed=PANEL_SEED, blocks_sha256=hashlib.sha256(manifest).hexdigest(),
                   rows=len(rows), errors=len(failures), error_examples=failures[:5], audit_only_calls=0,
                   paid_objective_calls=sum(row["physical"] for row in rows),
                   bootstrap_draws=BOOTSTRAPS, bootstrap_seed=BOOT_SEED,
                   primary_contrast="coverage minus uniform at normalized gap <= 0.01",
                   sources_sha256={s: pilot.checksum(ROOT / s) for s in sources},
                   raw_sha256=pilot.checksum(raw), python=platform.python_version(),
                   platform=platform.platform(), workers=workers)
    if failures:
        summary["gate"] = dict(passed=False, reason="failed trials")
    else:
        summary.update(analyze(rows))
    with (output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{len(rows)} confirmation trials, {len(failures)} errors; output in {output}", flush=True)
    if failures:
        raise RuntimeError("failed trials preserved in trial data and summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for raw trials and summary")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
