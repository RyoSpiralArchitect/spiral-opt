"""Compare complete public API calls on four unused blocks of the v0.18 panel."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
for key in THREAD_VARS:
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
from experiment import MODES, check_freeze, dump, execute, objhash, one_group, sha
from panel import Function, generate

BUDGETS = (256, 512, 2048)
POLISHERS = ("lbfgsb", "contract_secant")
SOLVER_SEED = 17
ORDER_SEED = 20261204
BATCHES = 3
REPEATS = 7
THRESHOLD = 0.98


def measures(result):
    logical = result["logical_result"]
    sessions = result.get("session_accounting", {})
    return {
        "query_sha256": logical["query_sha256"],
        "logical_without_queries_sha256": objhash({k: v for k, v in logical.items() if k != "queries"}),
        "evaluation_sha256": result["accounting"]["evaluation_sha256"],
        "n_requests": result["n_requests"],
        "nfev": result["nfev"],
        "n_cache_hits": result["n_cache_hits"],
        "solver_calls": sessions.get("executed_solver_calls", len(logical["polish_sessions"])),
        "replayed_sessions": sessions.get("replayed_sessions", 0),
        "replayed_requests": sessions.get("replayed_requests", 0),
    }


def record(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()


def parity(cases, params, output):
    expected = {}
    with (output / "parity.jsonl").open("x") as stream:
        for task, budget, polisher in cases:
            for result in one_group((params[task], SOLVER_SEED, budget, polisher)):
                mode = result["mode"]
                row = {k: result[k] for k in ("task", "budget", "polisher", "mode", "seed", "error")}
                row["external_physical_calls"] = result["external_physical_calls"]
                if row["error"] is None:
                    metrics = measures(result)
                    row.update(metrics, full_logical_sha256=result["logical_result_sha256"],
                               external_physical_sha256=result["external_physical_sha256"])
                    if result["n_requests"] != budget:
                        row["error"] = "requested budget was not consumed"
                    else:
                        expected[(task, budget, polisher, mode)] = metrics
                record(stream, row)
    if len(expected) != len(cases) * len(MODES):
        raise RuntimeError("Incomplete parity gate. Inspect parity.jsonl.")
    return expected


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["budget"], row["polisher"])].append(row)
    cases = []
    strata = defaultdict(list)
    for (task, budget, polisher), group in sorted(grouped.items()):
        case = {"task": task, "budget": budget, "polisher": polisher}
        for clock in ("wall", "cpu"):
            ms = {m: statistics.median(r[clock + "_ns"] for r in group if r["mode"] == m) / 1e6
                  for m in MODES}
            case[clock + "_ms"] = ms
            for control in ("values", "heavy"):
                case[f"{clock}_compact_over_{control}"] = ms["compact"] / ms[control]
                case[f"{clock}_compact_minus_{control}_ms"] = ms["compact"] - ms[control]
        cases.append(case)
        strata[(budget, polisher)].append(case)

    strata_rows = []
    for (budget, polisher), members in sorted(strata.items()):
        summary = {"budget": budget, "polisher": polisher, "cases": len(members)}
        for clock in ("wall", "cpu"):
            for control in ("values", "heavy"):
                key = f"{clock}_compact_over_{control}"
                ratios = [c[key] for c in members]
                summary[key] = {"median": statistics.median(ratios), "min": min(ratios),
                                "max": max(ratios), "faster_cases": sum(r < 1 for r in ratios)}
                key = f"{clock}_compact_minus_{control}_ms"
                summary[key] = statistics.median(c[key] for c in members)
        strata_rows.append(summary)
    return {"cases": cases, "strata": strata_rows}


def run(output):
    check_freeze()
    panel = generate(16)
    if panel[:48] != json.loads((ROOT / "manifest.json").read_text()):
        raise RuntimeError("Regenerated original panel differs from the archived manifest")
    params = {p["name"]: p for p in panel if p["block"] in (12, 13, 14, 15) and p["condition"] == "far_fine"}
    if len(params) != 4:
        raise RuntimeError("Expected four fresh far_fine tasks")
    cases = [(task, budget, polisher) for task in params for budget in BUDGETS for polisher in POLISHERS]
    output.mkdir(parents=True, exist_ok=False)
    gc.enable()
    affinity = None
    pinned = None
    if hasattr(os, "sched_getaffinity"):
        affinity = sorted(os.sched_getaffinity(0))
        try:
            os.sched_setaffinity(0, {affinity[0]})
            pinned = affinity[0]
        except OSError:
            pass
    dump(output / "run_config.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
        "thread_env": {k: os.environ[k] for k in THREAD_VARS}, "gc_enabled": gc.isenabled(),
        "logical_cpus": os.cpu_count(), "loadavg_start": os.getloadavg() if hasattr(os, "getloadavg") else None,
        "available_cpus": affinity, "pinned_cpu": pinned, "solver_seed": SOLVER_SEED,
        "order_seed": ORDER_SEED, "batches": BATCHES, "repeats": REPEATS,
        "budgets": BUDGETS, "polishers": POLISHERS, "modes": MODES, "primary_threshold": THRESHOLD,
        "parameters": list(params.values()), "archived_freeze_sha256": sha(ROOT / "freeze.json"),
        "protocol_sha256": sha(HERE / "PROTOCOL.md"), "driver_sha256": sha(Path(__file__)),
    })
    expected = parity(cases, params, output)
    functions = {task: Function(p) for task, p in params.items()}
    kwargs = {(t, b, p): dict(seed=SOLVER_SEED, max_requests=b, polisher=p, reuse="tail",
                              deterministic=True, objective_revision=t + ":manifest-v018",
                              requested_gap=1e-6, trace=False) for t, b, p in cases}
    rng = np.random.default_rng(ORDER_SEED)
    rows = []
    with (output / "timing.jsonl").open("x") as stream:
        for batch in range(BATCHES + 1):
            warmup = batch == 0
            for index in rng.permutation(len(cases)):
                case = cases[int(index)]
                task, budget, polisher = case
                fun, kw = functions[task], kwargs[case]
                for rep in range(1 if warmup else REPEATS):
                    for pos, mode in enumerate(rng.permutation(MODES)):
                        mode = str(mode)
                        row = dict(task=task, budget=budget, polisher=polisher, mode=mode, seed=SOLVER_SEED,
                                   batch=batch, warmup=warmup, repeat=rep, order_in_pair=pos)
                        try:
                            cpu = time.process_time_ns()
                            wall = time.perf_counter_ns()
                            result = execute(mode, fun, kw)
                            elapsed_wall = time.perf_counter_ns() - wall
                            elapsed_cpu = time.process_time_ns() - cpu
                            metrics = measures(result)
                            del result
                            row.update(metrics, wall_ns=elapsed_wall, cpu_ns=elapsed_cpu)
                            if metrics != expected[case + (mode,)]:
                                raise RuntimeError("untraced output differs from the parity gate")
                        except Exception as exc:
                            record(stream, dict(row, error=f"{type(exc).__name__}: {exc}"))
                            raise
                        record(stream, row)
                        if not warmup:
                            rows.append(row)
            print("warmup complete" if warmup else f"batch {batch} complete", flush=True)
    by_batch = {str(b): summarize([r for r in rows if r["batch"] == b]) for b in range(1, BATCHES + 1)}
    primary = [s["wall_compact_over_values"]["median"] for stats in by_batch.values()
               for s in stats["strata"] if s["budget"] == 2048 and s["polisher"] == "lbfgsb"]
    if len(rows) != len(expected) * BATCHES * REPEATS or len(primary) != BATCHES:
        raise RuntimeError("Incomplete timing panel")
    dump(output / "summary.json", {
        "loadavg_end": os.getloadavg() if hasattr(os, "getloadavg") else None,
        "parity_cases": len(cases), "parity_calls": len(expected), "warmup_calls": len(expected),
        "timed_calls": len(rows), "pooled": summarize(rows), "by_batch": by_batch,
        "primary": {"budget": 2048, "polisher": "lbfgsb", "per_batch_wall_compact_over_values": primary,
                    "threshold": THRESHOLD, "met_all_batches": all(x <= THRESHOLD for x in primary)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new directory for this run")
    run(parser.parse_args().output)
