"""Check observation-only routing, branch equivalence and paired decisions from raw rows."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.allocation_sweep import verify
from experiments.refinement_sweep import cases

CONTROL, RELIEF, ROUTER = "p12-interleave", "r-spread-steep-off", "routed-four"
ARMS = (CONTROL, RELIEF, ROUTER)
STAGES = {"confirm": (4096, 202612047301), "transfer": (2048, 202612047302)}
BOOT_SEED = 202612047311


@lru_cache(maxsize=16)
def grid(bounds, budget):
    lo, hi = bounds
    n = budget-48
    return [min(hi, lo + (hi-lo)*(i / (n-1))) for i in range(n-1)] + [hi]


def check_scout(block, cell):
    family, width, budget = cell
    objective, bounds, _, _ = cases.make_case(block, family, width)
    xs = grid(bounds, budget)
    values = list(map(objective, xs))
    # Each run of equal values contributes at most one local minimum. Both
    # edges count as having a missing neighbor higher than the observed one.
    levels = [float("inf"), *(v for v, _ in groupby(values)), float("inf")]
    minima = sum(b < a and b < c for a, b, c in zip(levels, levels[1:], levels[2:]))
    ordered = hashlib.sha256(b"".join(verify.PAIR.pack(x,y) for x,y in zip(xs, values))).hexdigest()
    return minima, ordered


def audit_stage(stage, directory, used):
    n, seed = STAGES[stage]
    blocks, block_hash, cells = verify.new_panel(stage, used, STAGES)
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text())
    raw_path = directory / "trials.csv.gz"
    verify.require(verify.file_hash(raw_path) == summary["raw_sha256"] and
                   block_hash == summary["blocks_sha256"] and summary["panel_seed"] == seed and
                   summary["blocks"] == n and summary["errors"] == 0 and
                   summary["bootstrap_seed"] == BOOT_SEED and summary["bootstrap_draws"] == 5000,
                   "routed stage manifest differs from prescribed input")
    source_hashes = summary["source_sha256"]
    for filename, expected in source_hashes.items():
        verify.require(verify.file_hash(ROOT / filename) == expected, f"routed source mismatch: {filename}")
    required = {"experiments/allocation_sweep/routed.py", "experiments/allocation_sweep/relief.py",
                "experiments/allocation_sweep/route_study.py", "experiments/allocation_sweep/solver.py",
                "experiments/adaptive_scout/solver.py", "spiral_refine_schedule.py"}
    verify.require(required.issubset(source_hashes), "missing routed source commitment")
    raw_examples = directory / "examples.json.gz"
    verify.require(verify.file_hash(raw_examples) == summary["examples_sha256"], "routed example hash differs")

    cells_by_key = {cell: i for i, cell in enumerate(cells)}
    rows_by_arm = {arm: verify.Records(n, cells) for arm in ARMS}
    routed_branches = Counter({CONTROL: 0, RELIEF: 0})
    family_routing = defaultdict(Counter)
    hit_per_stratum = defaultdict(Counter)
    prefix_reads = audit_reads = derived_scout_calls = 0
    keys = lambda row: (int(row["block"]), row["family"], float(row["width"]), int(row["budget"]))
    with gzip.open(raw_path, "rt") as stream:
        for (b, f, w, cap), group in groupby(csv.DictReader(stream), key=keys):
            group = list(group)
            indexed = {r["arm"]: r for r in group}
            verify.require(0 <= b < n and (f,w,cap) in cells_by_key and
                           len(group) == 3 and set(indexed) == set(ARMS), "bad paired case")
            idx = b*len(cells) + cells_by_key[f,w,cap]
            count, scout_hash = check_scout(blocks[b], (f,w,cap))
            derived_scout_calls += cap-48
            branch = CONTROL if count >= 4 else RELIEF
            routed_branches[branch] += 1
            family_routing[f][branch] += 1
            for arm, row in indexed.items():
                rows_by_arm[arm].add(idx,row,blocks[b],(f,w,cap))
                verify.require(row["branch"] == branch and int(row["basin_count"]) == count and
                               row["scout_sha256"] == scout_hash, "choice differs from the paid observations")
                verify.require(int(row["physical"]) == int(indexed[CONTROL]["physical"]), "paired cost changed")
                hit_per_stratum[branch][arm] += float(row["gap"]) <= .01
            routed, selected = indexed[ROUTER], indexed[branch]
            for key in ("physical", "evaluations_sha256", "x", "fun", "explore_calls", "polish_calls"):
                verify.require(routed[key] == selected[key], f"selected continuation mismatch: {key}")
            reads, checks = int(routed["prefix_replay_reads"]), int(routed["audit_replay_reads"])
            verify.require(reads == cap-48 and checks == (int(selected["physical"]) if branch == CONTROL else 0),
                           "invalid internal replay counts")
            prefix_reads += reads
            audit_reads += checks
    all_indices = range(n*len(cells))
    total_rows = 3*len(all_indices)
    for branch, records in hit_per_stratum.items():
        for arm, hits in records.items():
            verify.require(hits == summary["strata"][branch][arm]["primary_hits"], "incorrect stratum counts")
    verify.require(prefix_reads == summary["prefix_replay_reads"] and audit_reads == summary["audit_replay_reads"]
                   and len(all_indices) == summary["verified_router_pairs"], "incorrect replay metadata")
    verify.require(total_rows == summary["rows"] and routed_branches == summary["route_counts"],
                   "incomplete routed factorial or incorrect routing frequency")
    paid = sum(sum(row.calls) for row in rows_by_arm.values())
    verify.require(paid == summary["paid_objective_calls"], "total paid calls disagree")
    overall, family_hits = {}, defaultdict(dict)
    for arm, rows in rows_by_arm.items():
        verify.require(all(rows.calls), "missing routed case")
        overall[arm] = verify.check_metrics(rows, all_indices, summary["overall"][arm])
        for family in family_routing:
            ids = [i for i in all_indices if cells[i%len(cells)][0] == family]
            m = verify.check_metrics(rows, ids, summary["families"][family][arm])
            family_hits[arm][family] = m["primary_hits"]
        for i, (f, w, cap) in enumerate(cells):
            verify.check_metrics(rows, range(i,len(all_indices),len(cells)), summary["cells"][f"{f}/{w}/{cap}"][arm])
    comparisons = {}
    gates = {}
    for arm in (RELIEF, ROUTER):
        actual = verify.paired_inference(rows_by_arm[arm], rows_by_arm[CONTROL], len(cells), BOOT_SEED)
        for key, _ in verify.LEVELS:
            a, b = actual[key], summary["paired"][arm][key]
            verify.require(all(math.isclose(x,y,abs_tol=1e-13) for x,y in
                               zip([a["gain"], *a["ci95"]], [b["gain"], *b["ci95"]])), "incorrect routed CI")
        delta = overall[arm]["primary_hits"] - overall[CONTROL]["primary_hits"]
        least = min(family_hits[arm][f]-v for f,v in family_hits[CONTROL].items())
        good = ((100*delta >= len(all_indices) and actual["primary"]["ci95"][0] > 0 and
                 100*least >= -2 * n * 4) if stage == "confirm" else
                (100*delta >= -len(all_indices) and 100*least >= -5 * n * 4))
        verify.require(summary["gates"][arm]["passed"] == good, "routed gate mismatch")
        comparisons[arm] = actual
        gates[arm] = good
    verify.require(summary["gate"]["passed"] == gates[ROUTER], "incorrect primary gate")
    return dict(stage=stage, summary_sha256=verify.file_hash(summary_path), raw_sha256=summary["raw_sha256"],
                rows=total_rows, paid_objective_calls=paid, measured_errors=summary["errors"],
                verified_casewise_routes=sum(routed_branches.values()), offline_scout_calls=derived_scout_calls,
                route_counts=dict(routed_branches), family_routing=family_routing, primary_hits_given_branch=hit_per_stratum,
                verified_internal_prefix_reads=prefix_reads, verified_internal_audit_reads=audit_reads,
                overall=overall, paired=comparisons, passed=gates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confirm", type=Path)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("--write", type=Path, help="create a new verified JSON result")
    args = parser.parse_args()
    if args.write and args.write.exists():
        raise FileExistsError(args.write)
    used = verify.prior_centers("relief")
    for stage in verify.RELIEF_STAGES:
        verify.new_panel(stage, used, verify.RELIEF_STAGES)
    previous = len(used)
    stages = [audit_stage(stage, getattr(args,stage), used) for stage in STAGES]
    out = dict(python=platform.python_version(), platform=platform.platform(), stages=stages, prior_centers=previous,
               new_centers=len(used)-previous, audit_source_sha256=verify.file_hash(Path(__file__)),
               common_verify_sha256=verify.file_hash(Path(verify.__file__)))
    text = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if args.write:
        with args.write.open("x", encoding="utf8") as target:
            target.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
