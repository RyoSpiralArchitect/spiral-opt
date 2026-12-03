"""Measure sequential allocation rules against the published p12-interleave solver."""
import argparse
from collections import Counter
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
import struct
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.allocation_sweep.solver import RULES, run_rule, trace_digest
from experiments.refinement_sweep import cases
from spiral_refine_schedule import run_schedule


CONTROL = "p12-interleave"
STAGES = {"screen": (256, 202612047101), "confirm": (2048, 202612047102), "transfer": (1024, 202612047103)}
KNOWN = ("flat_needle", "hidden", "asymmetric", "ripple_decoy")
WIDTHS = (0.015, 0.06)
BUDGETS = (256, 512)
BOOT_SEED, BOOT_DRAWS = 202612047111, 5000
PRIMARY, STRICT = 0.01, 0.001
PAIR = struct.Struct(">dd")
COLUMNS = ("block", "family", "width", "budget", "arm", "x", "fun", "gap", "scout_gap",
           "physical", "logical", "scout_calls", "explore_calls", "polish_calls",
           "scout_sha256", "evaluations_sha256", "trace_sha256", "error")
SOURCES = ("experiments/allocation_sweep/study.py", "experiments/allocation_sweep/solver.py",
           "experiments/refinement_sweep/cases.py", "experiments/strategy_sweep/panel.py",
           "spiral_refine.py", "spiral_refine_schedule.py")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_blocks(stage):
    size, seed = STAGES[stage]
    split = "transfer" if stage == "transfer" else "confirm"
    with patch.dict(cases.SIZES, {split: size}), patch.dict(cases.SPLIT_SEEDS, {split: seed}):
        return cases.make_blocks(split)


def design(stage):
    families = cases.TRANSFER_FAMILIES if stage == "transfer" else KNOWN
    return tuple(product(families, WIDTHS, BUDGETS))


def gap(value, minimum, scale):
    result = (value - minimum) / scale
    if not math.isfinite(result) or result < -1e-11:
        raise ValueError("invalid normalized gap")
    return max(0.0, result)


def measure(arm, objective, bounds, budget, minimum, scale, capture):
    count, n = 0, budget - 48
    best, best_x, scout_best, scout_hash = math.inf, None, None, None
    digest = hashlib.sha256()
    paid = [] if capture else None
    row = {"arm": arm, "trace_sha256": "", "error": ""}
    example = None

    def counted(x):
        nonlocal count, best, best_x, scout_best, scout_hash
        if count >= budget or not bounds[0] <= x <= bounds[1]:
            raise ValueError("out of bounds or over budget")
        count += 1
        y = float(objective(x))
        if not math.isfinite(y):
            raise ValueError("non-finite objective")
        digest.update(PAIR.pack(x, y))
        if capture:
            paid.append((x, y))
        if y < best:
            best, best_x = y, x
        if count == n:
            scout_best, scout_hash = best, digest.hexdigest()
        return y

    try:
        if arm == CONTROL:
            result = run_schedule(CONTROL, counted, bounds, budget)
            explore, polish = result["infill_calls"], result["refinement_calls"]
        else:
            result = run_rule(arm, counted, bounds, budget, capture=capture)
            explore, polish = result["explore_calls"], result["polish_calls"]
            if result["evaluations_sha256"] != digest.hexdigest():
                raise ValueError("external evaluation digest disagrees with solver")
            trace_hash = result["trace_sha256"]
            if len(trace_hash) != 64 or len(bytes.fromhex(trace_hash)) != 32:
                raise ValueError("invalid decision digest")
            row["trace_sha256"] = trace_hash
        if not (best_x is not None and result["scout_calls"] == n and result["cache_hits"] == 0
                and count == result["physical"] == result["logical"] == n + explore + polish <= budget
                and min(explore, polish) >= 0 and scout_hash is not None and result["scout_best"] == scout_best
                and PAIR.pack(best_x, best) == PAIR.pack(result["x"], result["fun"])):
            raise ValueError("paid-ledger or best-observation mismatch")
        row.update(x=best_x, fun=best, gap=gap(best, minimum, scale),
                   scout_gap=gap(scout_best, minimum, scale), logical=result["logical"], scout_calls=n,
                   explore_calls=explore, polish_calls=polish)
        if capture:
            example = {"evaluations": paid, "decisions": result.get("trace")}
            if arm != CONTROL:
                decisions = example["decisions"]
                if (decisions is None or len(decisions) != count
                        or trace_digest(arm, bounds, budget, decisions) != row["trace_sha256"]
                        or any(PAIR.pack(*event[-2:]) != PAIR.pack(*point) for event, point in zip(decisions, paid))):
                    raise ValueError("captured decisions disagree with observed evaluations or decision hash")
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row.update(physical=count, evaluations_sha256=digest.hexdigest(), scout_sha256=scout_hash)
    return row, example


def execute(job):
    stage, block, arms = job
    rows, examples, replay_cost = [], {}, 0
    for i, (family, width, budget) in enumerate(design(stage)):
        objective, bounds, minimum, scale = cases.make_case(block, family, width)
        capture = block["id"] == 0 and i == 0
        ref_scout = None
        for arm in arms:
            row, ex = measure(arm, objective, bounds, budget, minimum, scale, capture)
            row.update(block=block["id"], family=family, width=width, budget=budget)
            if arm == CONTROL:
                ref_scout = row["scout_sha256"]
            elif not row["error"] and row["scout_sha256"] != ref_scout:
                row["error"] = "candidate and incumbent did not use identical scout observations"
            if capture and not row["error"]:
                repeated, _ = measure(arm, objective, bounds, budget, minimum, scale, False)
                replay_cost += repeated["physical"]
                if any(repeated[k] != row[k] for k in ("error", "physical", "x", "fun",
                                                       "trace_sha256", "evaluations_sha256")):
                    row["error"] = "repeated run did not reproduce the trace"
                examples[arm] = dict(block=block["id"], family=family, width=width, budget=budget,
                                     evaluations_sha256=row["evaluations_sha256"], trace_sha256=row["trace_sha256"],
                                     **ex)
            rows.append(row)
    return rows, examples, replay_cost


@contextmanager
def compressed(path):
    with path.open("xb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0,
                                                compresslevel=4) as packed:
        with io.TextIOWrapper(packed, encoding="utf-8", newline="") as wrapper:
            yield wrapper


class Metrics:
    def __init__(self):
        self.primary = self.strict = self.scout_hits = self.cost = self.explore = self.polish = 0
        self.capped = []

    def add(self, row):
        self.primary += row["gap"] <= PRIMARY
        self.strict += row["gap"] <= STRICT
        self.scout_hits += row["scout_gap"] <= PRIMARY
        self.cost += row["physical"]
        self.explore += row["explore_calls"]
        self.polish += row["polish_calls"]
        self.capped.append(min(1.0, row["gap"]))

    def report(self):
        n = len(self.capped)
        return dict(rows=n, primary_hits=self.primary, strict_hits=self.strict, scout_primary_hits=self.scout_hits,
                    target_rate=self.primary/n, strict_rate=self.strict/n, mean_capped_gap=math.fsum(self.capped)/n,
                    mean_physical=self.cost/n, mean_explore_calls=self.explore/n, mean_polish_calls=self.polish/n)


def rank(scores, mismatches):
    return sorted((arm for arm in RULES if not mismatches[arm]),
                  key=lambda arm: (-scores[arm]["primary_hits"], -scores[arm]["strict_hits"],
                                   scores[arm]["mean_capped_gap"], arm))


def selection(path, hashes):
    if path is None:
        raise ValueError("holdout requires the committed screen summary")
    report = json.loads(path.read_text())
    arms = set(RULES) | {CONTROL}
    if (report["stage"] != "screen" or report["errors"] or set(report["overall"]) != arms
            or report["rows"] != STAGES["screen"][0] * len(design("screen")) * len(arms)
            or report["source_sha256"] != hashes):
        raise ValueError("incomplete or incompatible screen selection")
    ranked = rank(report["overall"], report["paired_cost_mismatches"])
    if not ranked or ranked != report["ranked"] or ranked[0] != report["winner"]:
        raise ValueError("winner and ranking disagree")
    return ranked[0]


def quantile(sorted_values, p):
    position = (len(sorted_values)-1) * p
    left = math.floor(position)
    return sorted_values[left] + (position-left)*(sorted_values[math.ceil(position)]-sorted_values[left])


def bootstrap(vectors, cells):
    n = len(vectors)
    denom = n * cells
    rng = random.Random(BOOT_SEED)
    columns = tuple(zip(*vectors))
    draws = ([], [])
    for _ in range(BOOT_DRAWS):
        ids = [rng.randrange(n) for _ in range(n)]
        for column, values in zip(columns, draws):
            values.append(sum(column[i] for i in ids)/denom)
    output = {}
    for name, column, values in zip(("primary", "strict"), columns, draws):
        values.sort()
        output[name] = {"gain": sum(column)/denom, "ci95": [quantile(values, p) for p in (.025, .975)]}
    return output


def gate(stage, winner, overall, families, paired, same_cost):
    def hits(report):
        return report[winner]["primary_hits"] - report[CONTROL]["primary_hits"]

    floor = 2 if stage == "confirm" else 5
    checks = dict(equal_cost_each_pair=same_cost,
                  family_guard=all(100 * hits(f) >= -floor * f[CONTROL]["rows"] for f in families.values()))
    if stage == "confirm":
        checks.update(primary_gain_at_least_one_point=100 * hits(overall) >= overall[CONTROL]["rows"],
                      primary_lower_above_zero=paired["primary"]["ci95"][0] > 0)
    else:
        checks.update(primary_within_one_point=100 * hits(overall) >= -overall[CONTROL]["rows"])
    return dict(passed=all(checks.values()), checks=checks)


def run(stage, output, workers, chosen):
    if workers < 1 or (chosen is not None and stage == "screen"):
        raise ValueError("invalid selection or worker count")
    hashes = {p: sha(ROOT/p) for p in SOURCES}
    winner = None if stage == "screen" else selection(chosen, hashes)
    arms = (CONTROL, *(sorted(RULES) if winner is None else [winner]))
    cohorts = {s: make_blocks(s) for s in STAGES}
    centers = [b["center"] for blocks in cohorts.values() for b in blocks]
    if len(set(centers)) != len(centers):
        raise ValueError("overlapping block centers")
    blocks, conditions = cohorts[stage], design(stage)
    output.mkdir(parents=True, exist_ok=False)
    raw = output/"trials.csv.gz"
    overall = {arm: Metrics() for arm in arms}
    families = {f: {arm: Metrics() for arm in arms} for f, _, _ in conditions}
    cells = {c: {arm: Metrics() for arm in arms} for c in conditions}
    errors, total, cost, replay_cost = 0, 0, 0, 0
    failures, vectors, examples = [], [], {}
    mismatch = Counter({a: 0 for a in arms[1:]})
    interrupted = None
    try:
        with compressed(raw) as stream, ProcessPoolExecutor(max_workers=workers) as pool:
            writer = csv.DictWriter(stream, COLUMNS, lineterminator="\n")
            writer.writeheader()
            for block_id, (rows, ex, extra) in enumerate(pool.map(execute, ((stage, b, arms) for b in blocks))):
                if len(rows) != len(conditions)*len(arms):
                    raise ValueError("incomplete measured block")
                examples.update(ex)
                replay_cost += extra
                delta = [0, 0]
                ref = None
                for row, (cell, arm) in zip(rows, product(conditions, arms)):
                    if (row["block"], row["family"], row["width"], row["budget"], row["arm"]) != (block_id, *cell, arm):
                        raise ValueError("unexpected result identity")
                    writer.writerow(row)
                    total += 1
                    cost += row["physical"]
                    if row["error"]:
                        errors += 1
                        if len(failures) < 6:
                            failures.append(row)
                    if arm == CONTROL:
                        ref = row
                    else:
                        mismatch[arm] += row["physical"] != ref["physical"]
                    if row["error"]:
                        continue
                    overall[arm].add(row)
                    families[cell[0]][arm].add(row)
                    cells[cell][arm].add(row)
                    if winner is not None and arm == winner and not ref["error"]:
                        for i, t in enumerate((PRIMARY, STRICT)):
                            delta[i] += int(row["gap"] <= t) - int(ref["gap"] <= t)
                vectors.append(delta)
                if (block_id+1) % max(1, len(blocks)//8) == 0:
                    print(f"{stage} {block_id+1}/{len(blocks)} blocks, {total} trials, {errors} errors", flush=True)
    except Exception as exc:
        interrupted = f"{type(exc).__name__}: {exc}"
    ex_path = output/"examples.json.gz"
    with compressed(ex_path) as file:
        json.dump(examples, file, sort_keys=True, separators=(",", ":"), allow_nan=False)
    manifest = json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode()
    summary = dict(stage=stage, blocks=len(blocks), panel_seed=STAGES[stage][1], blocks_sha256=hashlib.sha256(manifest).hexdigest(),
                   rows=total, errors=errors, error_examples=failures, interrupted=interrupted, workers=workers,
                   paid_objective_calls=cost, audit_only_calls=replay_cost, primary=PRIMARY, strict=STRICT,
                   bootstrap_seed=BOOT_SEED, bootstrap_draws=BOOT_DRAWS,
                   source_sha256=hashes, selection_sha256=sha(chosen) if chosen else None,
                   raw_sha256=sha(raw), examples_sha256=sha(ex_path), python=platform.python_version(),
                   platform=platform.platform(), paired_cost_mismatches=dict(mismatch))
    complete = total == len(arms)*len(conditions)*len(blocks) and set(examples) == set(arms)
    if interrupted is None and not errors and complete:
        scores = {a: m.report() for a, m in overall.items()}
        family_reports = {f: {a: m.report() for a, m in arm_scores.items()} for f, arm_scores in families.items()}
        cell_reports = {f"{f}/{w}/{b}": {a: m.report() for a, m in arm_scores.items()}
                        for (f, w, b), arm_scores in cells.items()}
        summary.update(overall=scores, families=family_reports, cells=cell_reports)
        if stage == "screen":
            ranked = rank(scores, mismatch)
            summary.update(ranked=ranked, winner=ranked[0] if ranked else None)
        else:
            paired = bootstrap(vectors, len(conditions))
            summary.update(winner=winner, paired=paired,
                           gate=gate(stage, winner, scores, family_reports, paired, mismatch[winner] == 0))
    else:
        summary.update(gate={"passed": False, "reason": "incomplete or failed measurements"})
    with (output/"summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if interrupted or errors or not complete or (stage == "screen" and not summary["winner"]):
        raise RuntimeError(f"{stage} failed; recorded evidence in {output}")
    print(f"{stage} done: {summary['winner']}, {total} trials, {cost} objective calls", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=STAGES)
    cli.add_argument("output", type=Path, help="new directory for raw CSV, examples and summary")
    cli.add_argument("--selection", type=Path, help="frozen screen/summary.json")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    run(args.stage, args.output, args.workers, args.selection)
