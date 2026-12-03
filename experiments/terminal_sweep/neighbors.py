"""Test the frozen 2-call finishing rule and neighboring 1-, 3- and 4-call rules."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import importlib.util
import json
from pathlib import Path
import platform
import random
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.terminal_sweep import solver, study


CUTOFFS = (1, 2, 3, 4)
RULES = {f"t{k}-vertex": (k, "vertex") for k in CUTOFFS}
ANCHOR = "t2-vertex"
ARMS = (*study.CONTROLS, *RULES)
PANELS = {"confirm": {"familiar": (4096, 202612048201)}, "transfer": {"affine": (2048, 202612048202)}}
BOOT_SEED, DRAWS = 202612048211, 5000
SOURCES = (*study.SOURCES, "experiments/terminal_sweep/neighbors.py")


def load_vertex_kernel():
    # A separate module namespace lets us reuse the frozen algorithm with two extra cutoff IDs.
    # A library user's original solver.RULES and concurrent run_rule calls stay independent.
    spec = importlib.util.spec_from_file_location("experiments.terminal_sweep._neighbor_kernel", solver.__file__)
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    kernel.RULES = RULES.copy()
    return kernel


KERNEL = load_vertex_kernel()


def run_vertex(cutoff, fun, bounds, budget, capture=False):
    """Run a fixed vertex finish using the same paid prefix as the parent up to budget−cutoff."""
    if type(cutoff) is not int or cutoff not in CUTOFFS:
        raise ValueError("cutoff must be 1, 2, 3 or 4")
    return KERNEL.run_rule(f"t{cutoff}-vertex", fun, bounds, budget, capture=capture)


def execute(job):
    # The worker sets its own registry under both fork and spawn.
    with patch.multiple(study, solver=KERNEL, CUTOFFS=CUTOFFS):
        return study.execute(job)


def comparisons(vectors):
    """Paired block bootstrap across every reported contrast with shared draws."""
    pairs = [(arm, ref) for arm in RULES for ref in study.CONTROLS]
    pairs.extend((arm, ANCHOR) for arm in RULES if arm != ANCHOR)
    columns = tuple(zip(*vectors))
    index = {arm: 2*i for i, arm in enumerate(ARMS)}
    n = len(vectors)
    denom = n*16
    rng = random.Random(BOOT_SEED)
    draws = {(a, ref, k): [] for a, ref in pairs for k in range(2)}
    for _ in range(DRAWS):
        sampled = [rng.randrange(n) for _ in range(n)]
        sums = [sum(col[i] for i in sampled) for col in columns]
        for a, ref in pairs:
            for k in range(2):
                draws[a,ref,k].append((sums[index[a]+k] - sums[index[ref]+k])/denom)
    totals = [sum(col) for col in columns]
    output = {a: {} for a in RULES}
    for a, ref in pairs:
        item = {}
        for k, level in enumerate(("primary", "strict")):
            values = sorted(draws[a,ref,k])
            result = dict(gain=(totals[index[a]+k]-totals[index[ref]+k])/denom,
                          ci95=[study.common.quantile(values, p) for p in (.025,.975)])
            if ref == ANCHOR and level == "strict":
                result["ci_bonferroni"] = [study.common.quantile(values,p) for p in (.05/12, 1-.05/12)]
            item[level] = result
        output[a][ref] = item
    return output


def run(stage, output, workers, selection):
    if workers < 1:
        raise ValueError("workers must be positive")
    main_hashes = {p: study.common.sha(ROOT/p) for p in study.SOURCES}
    if study.load_selection(selection, main_hashes) != ANCHOR:
        raise ValueError("the prespecified anchor is not the original locked winner")
    with patch.object(study, "PANELS", PANELS):
        panels = study.blocks_for(stage)
    domain, blocks = next(iter(panels.items()))
    design = study.cells_for(domain)
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.dumps(panels, sort_keys=True, separators=(",", ":"))
    with study.common.compressed(output/"blocks.json.gz") as f:
        f.write(manifest)
    def bucket():
        return {a:study.Metrics() for a in ARMS}
    totals = bucket()
    families = {f:bucket() for f, _, _ in design}
    cells = {c:bucket() for c in design}
    mismatches = Counter({a:0 for a in ARMS[1:]})
    rows = paid = errors = checked = 0
    vectors, failures, examples = [], [], {}
    interrupted = None
    raw = output/"trials.csv.gz"
    try:
        with study.common.compressed(raw) as f, ProcessPoolExecutor(max_workers=workers) as pool:
            writer = csv.DictWriter(f, study.COLUMNS, lineterminator="\n")
            writer.writeheader()
            for j,(batch,witnesses) in enumerate(pool.map(execute, ((domain,b,ARMS) for b in blocks))):
                if len(batch) != len(design)*len(ARMS):
                    raise ValueError("incomplete block")
                if witnesses:
                    examples[domain] = witnesses
                hits = [0]*(2*len(ARMS))
                for i, cell in enumerate(design):
                    group = batch[i*len(ARMS):(i+1)*len(ARMS)]
                    for h,(arm,r) in enumerate(zip(ARMS, group)):
                        if (r["domain"], r["block"], r["family"], r["width"], r["budget"], r["arm"]) != (
                                domain, blocks[j]["id"], *cell, arm):
                            raise ValueError("unexpected measurement identity")
                        writer.writerow(r)
                        rows += 1
                        paid += r["physical"]
                        if arm != study.LEGACY:
                            mismatches[arm] += any(r["physical"] != ref["physical"] for ref in group[:2])
                        if r["error"]:
                            errors += 1
                            if len(failures) < 8:
                                failures.append(r)
                            continue
                        for table in (totals,families[cell[0]],cells[cell]):
                            table[arm].add(r)
                        checked += arm in RULES
                        hits[2*h] += r["gap"] <= study.common.PRIMARY
                        hits[2*h+1] += r["gap"] <= study.common.STRICT
                vectors.append(hits)
                if (j+1) % max(1,len(blocks)//8) == 0:
                    print(f"{stage} {j+1}/{len(blocks)} blocks, {rows} rows, {errors} errors",flush=True)
    except Exception as exc:
        interrupted = f"{type(exc).__name__}: {exc}"
    exfile = output/"examples.json.gz"
    with study.common.compressed(exfile) as f:
        json.dump(examples, f,sort_keys=True,separators=(",",":"),allow_nan=False)
    summary = dict(stage=stage,winner=ANCHOR,blocks=len(blocks),domain_blocks={domain:len(blocks)},
                   seeds={domain:PANELS[stage][domain][1]},blocks_sha256=study.binary_hash(manifest.encode()),
                   source_sha256={p:study.common.sha(ROOT/p) for p in SOURCES},
                   selection_sha256=study.common.sha(selection),raw_sha256=study.common.sha(raw),
                   examples_sha256=study.common.sha(exfile),rows=rows,paid_objective_calls=paid,audit_only_calls=0,
                   exact_prefix_checks=checked,paired_cost_mismatches=dict(mismatches),
                   bootstrap_seed=BOOT_SEED,bootstrap_draws=DRAWS,neighbor_contrasts_in_family=6,
                   strict_neighbor_quantiles=[.05/12,1-.05/12],errors=errors,error_examples=failures,
                   interrupted=interrupted,primary=study.common.PRIMARY,strict=study.common.STRICT,
                   workers=workers,python=platform.python_version(),platform=platform.platform())
    complete = (not interrupted and not errors and rows == len(blocks)*len(design)*len(ARMS)
                and set(examples.get(domain,{})) == set(ARMS))
    def report(table):
        return {arm:stats.report() for arm,stats in table.items()}
    if complete:
        scores = report(totals)
        paired = comparisons(vectors)
        legacy_gate, joint_gate = study.gates(scores, ANCHOR, paired[ANCHOR], not any(mismatches.values()))
        summary.update(overall=scores,domains={domain:scores},families={k:report(v) for k,v in families.items()},
                       cells={f"{f}/{w}/{b}":report(v) for (f,w,b),v in cells.items()},paired=paired,
                       legacy_gate=legacy_gate,gate=joint_gate)
    else:
        summary["gate"] = dict(passed=False,reason="incomplete or failed measurement")
    with (output/"summary.json").open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    if not complete:
        raise RuntimeError(f"incomplete measurements recorded at {output}")
    print(f"{stage} done: {rows} trials, {paid} paid calls, {checked} matching prefixes",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=PANELS)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--selection",type=Path,default=Path(__file__).with_name("results")/"screen"/"summary.json")
    args = parser.parse_args()
    run(args.stage,args.output,args.workers,args.selection)
