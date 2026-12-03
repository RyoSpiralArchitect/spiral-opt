"""Confirm the locked four-valley router against independently paid versions of its two branches."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.allocation_sweep import relief, routed, study
from spiral_refine import _minima
from spiral_refine_schedule import run_schedule


BASE, ADAPT, ROUTER = study.CONTROL, "r-spread-steep-off", "routed-four"
ARMS = (BASE, ADAPT, ROUTER)
STAGES = {"confirm": (4096, 202612047301), "transfer": (2048, 202612047302)}
BOOT_SEED = 202612047311
SOURCES = (*study.SOURCES, "experiments/allocation_sweep/relief.py",
           "experiments/adaptive_scout/solver.py", "experiments/allocation_sweep/routed.py",
           "experiments/allocation_sweep/route_study.py")
COLUMNS = (*study.COLUMNS, "basin_count", "branch", "prefix_replay_reads", "audit_replay_reads")


def make_blocks(stage):
    with patch.object(study, "STAGES", STAGES):
        return study.make_blocks(stage)


def measure(arm, objective, bounds, budget, minimum, scale, capture):
    history, scout_y = bytearray(), []
    n = budget - 48
    best_x, best, calls = None, math.inf, 0
    record = dict(arm=arm, trace_sha256="", error="", prefix_replay_reads=0, audit_replay_reads=0)
    example = None

    def counted(x):
        nonlocal best, best_x, calls
        if calls >= budget or not bounds[0] <= x <= bounds[1]:
            raise ValueError("out of bounds or exhausted budget")
        calls += 1
        y = float(objective(x))
        if not math.isfinite(y):
            raise ValueError("non-finite callback")
        history.extend(study.PAIR.pack(x, y))
        if calls <= n:
            scout_y.append(y)
        if y < best:
            best, best_x = y, x
        return y

    try:
        if arm == BASE:
            result = run_schedule(BASE, counted, bounds, budget)
            explore, polish = result["infill_calls"], result["refinement_calls"]
        elif arm == ADAPT:
            result = relief.run_rule(ADAPT, counted, bounds, budget, capture=capture)
            explore, polish = result["explore_calls"], result["polish_calls"]
        else:
            result = routed.run_router(counted, bounds, budget, capture=capture)
            explore, polish = result["explore_calls"], result["polish_calls"]
        if not (calls == result["physical"] == result["logical"] == n + explore + polish <= budget
                and n == result["scout_calls"] == len(scout_y) and result["cache_hits"] == 0
                and result["scout_best"] == min(scout_y) and min(explore, polish) >= 0
                and study.PAIR.pack(best_x, best) == study.PAIR.pack(result["x"], result["fun"])):
            raise ValueError("external cost, phase ledger or first-best mismatch")
        digest = hashlib.sha256(history).hexdigest()
        valleys = len(_minima(scout_y))
        selected = ADAPT if valleys < 4 else BASE
        record.update(basin_count=valleys, branch=selected, x=best_x, fun=best,
                      gap=study.gap(best, minimum, scale), scout_gap=study.gap(min(scout_y), minimum, scale),
                      logical=result["logical"], scout_calls=n, explore_calls=explore, polish_calls=polish)
        if arm != BASE:
            if result["evaluations_sha256"] != digest or len(bytes.fromhex(result["trace_sha256"])) != 32:
                raise ValueError("trace digest disagrees with paid callback observations")
            record["trace_sha256"] = result["trace_sha256"]
        if arm == ROUTER:
            if result["branch"] != selected or result["basin_count"] != valleys:
                raise ValueError("router disagrees with independent scout classification")
            record.update(prefix_replay_reads=result["prefix_replay_reads"], audit_replay_reads=result["audit_replay_reads"])
        if capture:
            decisions = result.get("trace")
            if arm == ADAPT:
                if relief.trace_digest(ADAPT, bounds, budget, decisions) != record["trace_sha256"]:
                    raise ValueError("unreproducible relief witness")
            if arm == ROUTER:
                if routed.trace_digest(bounds, budget, decisions) != record["trace_sha256"]:
                    raise ValueError("unreproducible router witness")
            example = dict(evaluations=list(study.PAIR.iter_unpack(history)), decisions=decisions,
                           evaluations_sha256=digest, trace_sha256=record["trace_sha256"],
                           basin_count=valleys, branch=selected)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    record.update(physical=calls, evaluations_sha256=hashlib.sha256(history).hexdigest(),
                  scout_sha256=hashlib.sha256(history[:n*study.PAIR.size]).hexdigest())
    return record, history, example


def execute(job):
    stage, block = job
    rows, examples = [], {}
    for i, (family, width, budget) in enumerate(study.design(stage)):
        objective, bounds, minimum, scale = study.cases.make_case(block, family, width)
        witnesses = block["id"] == 0 and i == 0
        measurements = {}
        for arm in ARMS:
            r, paid, witness = measure(arm, objective, bounds, budget, minimum, scale, witnesses)
            r.update(block=block["id"], family=family, width=width, budget=budget)
            measurements[arm] = (r, paid)
            if witness is not None:
                examples[arm] = dict(block=block["id"], family=family, width=width, budget=budget, **witness)
            if arm == ROUTER and not any(entry[0]["error"] for entry in measurements.values()):
                base = measurements[BASE][0]
                chosen, other = measurements[r["branch"]]
                prefix = (budget-48) * study.PAIR.size
                if any(other_paid[:prefix] != paid[:prefix] for _, other_paid in measurements.values()):
                    r["error"] = "unequal scout transcripts"
                elif (other != paid or any(r[k] != chosen[k] for k in ("physical", "logical", "explore_calls", "polish_calls"))
                      or study.PAIR.pack(r["x"], r["fun"]) != study.PAIR.pack(chosen["x"], chosen["fun"])):
                    r["error"] = "routed paid transcript or result differs from independently executed selected arm"
                elif any(item[0]["branch"] != base["branch"] for item in measurements.values()):
                    r["error"] = "scout classifications differ across arms"
            rows.append(r)
    return rows, examples


def bucket():
    return {a: study.Metrics() for a in ARMS}


def report(bucket):
    return {a: counter.report() for a, counter in bucket.items()}


def run(stage, output, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    panels = {s: make_blocks(s) for s in STAGES}
    centers = [b["center"] for blocks in panels.values() for b in blocks]
    if len(set(centers)) != len(centers):
        raise ValueError("overlapping centers")
    blocks, cells = panels[stage], study.design(stage)
    overall = bucket()
    per_family = {f: bucket() for f, _, _ in cells}
    per_cell = {c: bucket() for c in cells}
    per_branch = {s: bucket() for s in (BASE, ADAPT)}
    route_counts = Counter({s: 0 for s in per_branch})
    mismatches = Counter({a: 0 for a in ARMS[1:]})
    vectors = {a: [] for a in ARMS[1:]}
    paid = prefix_reads = audit_reads = total = errors = trace_pairs = 0
    failures, examples = [], {}
    interrupted = None
    output.mkdir(parents=True, exist_ok=False)
    raw, ex_file = output/"trials.csv.gz", output/"examples.json.gz"
    try:
        with study.compressed(raw) as stream, ProcessPoolExecutor(max_workers=workers) as pool:
            writer = csv.DictWriter(stream, COLUMNS, lineterminator="\n")
            writer.writeheader()
            for block_id, (batch, ex) in enumerate(pool.map(execute, ((stage, b) for b in blocks))):
                if len(batch) != len(cells)*len(ARMS):
                    raise ValueError("incomplete worker batch")
                examples.update(ex)
                delta = {a: [0, 0] for a in ARMS[1:]}
                for i, cell in enumerate(cells):
                    matched = batch[3*i:3*i+3]
                    base = matched[0]
                    for arm, r in zip(ARMS, matched):
                        if (r["block"], r["family"], r["width"], r["budget"], r["arm"]) != (block_id, *cell, arm):
                            raise ValueError("mismatched result identity")
                        writer.writerow(r)
                        total += 1
                        paid += r["physical"]
                        prefix_reads += r["prefix_replay_reads"]
                        audit_reads += r["audit_replay_reads"]
                        if r["error"]:
                            errors += 1
                            if len(failures) < 6:
                                failures.append(r)
                            continue
                        for group in (overall, per_family[cell[0]], per_cell[cell], per_branch[r["branch"]]):
                            group[arm].add(r)
                        if arm == ROUTER:
                            trace_pairs += int(not any(t["error"] for t in matched))
                            route_counts[r["branch"]] += 1
                        if arm != BASE and not base["error"]:
                            mismatches[arm] += r["physical"] != base["physical"]
                            for j, cutoff in enumerate((study.PRIMARY, study.STRICT)):
                                delta[arm][j] += int(r["gap"] <= cutoff) - int(base["gap"] <= cutoff)
                for a in vectors:
                    vectors[a].append(delta[a])
                if (block_id+1) % (len(blocks)//8) == 0:
                    print(f"{stage} {block_id+1}/{len(blocks)} blocks, {total} rows, {errors} errors", flush=True)
    except Exception as exc:
        interrupted = f"{type(exc).__name__}: {exc}"
    with study.compressed(ex_file) as stream:
        json.dump(examples, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
    manifest = json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode()
    summary = dict(stage=stage, winner=ROUTER, rules=list(ARMS), blocks=len(blocks), rows=total,
                   errors=errors, error_examples=failures, interrupted=interrupted, panel_seed=STAGES[stage][1],
                   blocks_sha256=hashlib.sha256(manifest).hexdigest(), source_sha256={p:study.sha(ROOT/p) for p in SOURCES},
                   raw_sha256=study.sha(raw), examples_sha256=study.sha(ex_file), primary=study.PRIMARY,
                   strict=study.STRICT, bootstrap_seed=BOOT_SEED, bootstrap_draws=study.BOOT_DRAWS,
                   workers=workers, python=platform.python_version(), platform=platform.platform(),
                   paid_objective_calls=paid, audit_only_calls=0, prefix_replay_reads=prefix_reads,
                   audit_replay_reads=audit_reads, route_counts=dict(route_counts), verified_router_pairs=trace_pairs,
                   paired_cost_mismatches=dict(mismatches))
    complete = not interrupted and not errors and total == len(blocks)*len(cells)*3 and trace_pairs == total//3
    if complete:
        scores = report(overall)
        families = {k:report(v) for k,v in per_family.items()}
        with patch.object(study, "BOOT_SEED", BOOT_SEED):
            paired = {a:study.bootstrap(vec, len(cells)) for a,vec in vectors.items()}
        gates = {a:study.gate(stage, a, scores, families, paired[a], not mismatches[a]) for a in vectors}
        summary.update(overall=scores, families=families, paired=paired, gates=gates, gate=gates[ROUTER],
                       cells={f"{f}/{w}/{n}":report(v) for (f,w,n),v in per_cell.items()},
                       strata={s:report(bucket_) for s,bucket_ in per_branch.items() if route_counts[s]})
    else:
        summary["gate"] = {"passed":False,"reason":"incomplete or failed measurement"}
    with (output/"summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not complete:
        raise RuntimeError(f"invalid measurement, records preserved in {output}")
    print(f"{stage} done: {total} trials, {paid} paid evaluations, {trace_pairs} exact router matches", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=STAGES)
    cli.add_argument("output", type=Path, help="new directory for raw CSV, witness traces and summary")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    run(args.stage, args.output, args.workers)
