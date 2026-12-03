"""Check allocation sweeps directly from their recorded trials and replay representative cases."""
import argparse
from array import array
import csv
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
import struct
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.refinement_sweep import cases
from experiments.strategy_sweep import panel
from spiral_refine_schedule import run_schedule

CONTROL = "p12-interleave"
STAGES = {"screen": (256, 202612047101), "confirm": (2048, 202612047102),
          "transfer": (1024, 202612047103)}
KNOWN = ("flat_needle", "hidden", "asymmetric", "ripple_decoy")
NOVEL = ("cusp", "double_basin", "chirp", "edge_well")
LEVELS = (("primary", 0.01), ("strict", 0.001))
PAIR = struct.Struct(">dd")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def archived_draws(n, seed, split):
    with patch.dict(cases.SIZES, {split: n}), patch.dict(cases.SPLIT_SEEDS, {split: seed}):
        return cases.make_blocks(split)


def prior_centers():
    """Recreate the earlier refinement, precision, phase, adaptive and strategy center streams."""
    prior = [cases.make_blocks(name) for name in cases.SIZES]
    for n, seed, split in ((384, 202612046001, "confirm"), (1024, 202612046002, "confirm"),
                           (768, 202612046003, "transfer"), (128, 202612046301, "confirm"),
                           (1024, 202612046303, "confirm")):
        prior.append(archived_draws(n, seed, split))
    prior.extend((panel.make_blocks("holdout", 4096)[2048:], panel.make_blocks("dev", 128),
                  panel.make_blocks("holdout", 512), panel.make_blocks("transfer", 384)))
    centers = {b["center"] for stream in prior for b in stream}
    require(len(centers) == sum(map(len, prior)), "duplicated historical center")
    return centers


def new_panel(stage, previous):
    n, seed = STAGES[stage]
    blocks = archived_draws(n, seed, "transfer" if stage == "transfer" else "confirm")
    centers = {b["center"] for b in blocks}
    require(len(centers) == n and centers.isdisjoint(previous), f"overlapping centers: {stage}")
    previous.update(centers)
    digest = hashlib.sha256(json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    families = NOVEL if stage == "transfer" else KNOWN
    cells = list(product(families, (0.015, 0.06), (256, 512)))
    return blocks, digest, cells


def check_digest(value):
    return len(value) == 64 and len(bytes.fromhex(value)) == 32


class Records:
    def __init__(self, n, cells):
        size = n * len(cells)
        self.gaps = array("d", [math.nan]) * size
        self.scout_gaps = array("d", [math.nan]) * size
        self.calls = array("H", [0]) * size
        self.explore = array("H", [0]) * size
        self.eval_hashes = bytearray(32 * size)
        self.scout_hashes = bytearray(32 * size)
        self.polish = array("H", [0]) * size
        self.example_decision = None

    def add(self, index, row, block, cell):
        cap = cell[2]
        physical, logical, scout, explore, polish = (int(row[k]) for k in
            ("physical", "logical", "scout_calls", "explore_calls", "polish_calls"))
        gap, scout_gap, x, y = map(float, (row["gap"], row["scout_gap"], row["x"], row["fun"]))
        require(not row["error"] and not self.calls[index], "failed or duplicated trial")
        require(0 < physical == logical == scout + explore + polish <= cap and
                scout == cap - 48 and min(explore, polish) >= 0, "invalid case ledger")
        require(check_digest(row["evaluations_sha256"]), "bad evaluation digest")
        require(check_digest(row["scout_sha256"]), "bad scouting digest")
        if row["arm"] != CONTROL:
            require(check_digest(row["trace_sha256"]), "bad decision digest")
        require(all(map(math.isfinite, (x, y, gap, scout_gap))) and 0 <= gap <= scout_gap + 1e-13,
                "nonfinite or inconsistent objective gap")
        low, high = panel.BOUNDS
        offset, scale = 0.0, 1.0
        if block["split"] == "transfer":
            low, high = [block["coordinate_shift"] + block["coordinate_scale"] * bound
                         for bound in panel.BOUNDS]
            offset, scale = block["value_shift"], block["value_gain"]
        normalized = (y - (offset - scale)) / scale
        require(low <= x <= high and normalized >= -1e-11 and
                math.isclose(gap, max(0.0, normalized), rel_tol=1e-12, abs_tol=1e-13),
                "incorrect normalized gap or out-of-bounds x")
        self.gaps[index], self.scout_gaps[index], self.calls[index], self.explore[index] = (
            gap, scout_gap, physical, explore)
        self.polish[index] = polish
        if index == 0:
            self.example_decision = row["trace_sha256"]
        self.eval_hashes[32*index:32*(index+1)] = bytes.fromhex(row["evaluations_sha256"])
        self.scout_hashes[32*index:32*(index+1)] = bytes.fromhex(row["scout_sha256"])

    def metrics(self, ids):
        gaps = [self.gaps[i] for i in ids]
        costs = [self.calls[i] for i in ids]
        n = len(gaps)
        explore = sum(self.explore[i] for i in ids)
        scout = sum(self.scout_gaps[i] <= .01 for i in ids)
        return dict(rows=n, scout_primary_hits=scout, mean_explore_calls=explore/n,
                    mean_polish_calls=sum(self.polish[i] for i in ids)/n,
                    primary_hits=sum(g <= .01 for g in gaps),
                    strict_hits=sum(g <= .001 for g in gaps),
                    mean_capped_gap=math.fsum(min(1.0, g) for g in gaps)/n,
                    mean_physical=sum(costs)/n)


def check_metrics(records, indices, saved):
    actual = records.metrics(indices)
    for key, value in actual.items():
        require(math.isclose(value, saved[key], rel_tol=1e-12, abs_tol=1e-13), f"metric mismatch: {key}")
    return actual


def paired_inference(winner, baseline, n_cells):
    n = len(baseline.gaps) // n_cells
    deltas, results = {}, {}
    for key, threshold in LEVELS:
        gains = [int(w <= threshold) - int(c <= threshold) for w, c in zip(winner.gaps, baseline.gaps)]
        deltas[key] = [sum(gains[i:i+n_cells]) for i in range(0, len(gains), n_cells)]
        results[key] = dict(gain=sum(gains)/len(gains), wins=gains.count(1), losses=gains.count(-1))
    draws = {key: [] for key in deltas}
    rng = random.Random(202612047111)
    for _ in range(5000):
        ids = [rng.randrange(n) for _ in range(n)]
        for key, delta in deltas.items():
            draws[key].append(sum(delta[i] for i in ids)/(n*n_cells))
    for key, values in draws.items():
        values.sort()
        ci = []
        for p in (.025, .975):
            index = p * (len(values) - 1)
            lo, hi = math.floor(index), math.ceil(index)
            ci.append(values[lo] + (index - lo) * (values[hi] - values[lo]))
        results[key]["ci95"] = ci
    return results


def replay(arm, row, block, cell):
    from experiments.allocation_sweep.solver import run_rule
    family, width, budget = cell
    objective, bounds, _, _ = cases.make_case(block, family, width)
    transcript, points = hashlib.sha256(), []

    def counted(x):
        y = objective(x)
        transcript.update(PAIR.pack(x, y))
        points.append((x, y))
        return y

    if arm == CONTROL:
        result = run_schedule(CONTROL, counted, bounds, budget)
    else:
        result = run_rule(arm, counted, bounds, budget, capture=True)
        require(result["trace_sha256"] == row["trace_sha256"], "replayed decision digest mismatch")
    n = budget - 48
    lo, hi = bounds
    for i, (x, _) in enumerate(points[:n]):
        expected = hi if i == n-1 else min(hi, lo + (hi-lo)*(i/(n-1)))
        require(struct.pack(">d", x) == struct.pack(">d", expected), "changed common uniform grid")
    require(len(points) == int(row["physical"]) and transcript.hexdigest() == row["evaluations_sha256"],
            "replayed observation digest mismatch")
    require(PAIR.pack(result["x"], result["fun"]) == PAIR.pack(float(row["x"]), float(row["fun"])),
            "replayed best point differs")
    return len(points)


def verify_examples(folder, summary, blocks, cells, data):
    from experiments.adaptive_scout.solver import run_scout, trace_digest as legacy_trace_digest
    from experiments.allocation_sweep.solver import trace_digest
    path = folder / "examples.json.gz"
    require(file_hash(path) == summary["examples_sha256"], "example bytes do not match manifest")
    with gzip.open(path, "rt") as stream:
        examples = json.load(stream)
    require(set(examples) == set(data), "missing example arm")
    for arm, record in examples.items():
        n, cell = record["block"], (record["family"], record["width"], record["budget"])
        index = n * len(cells) + cells.index(cell)
        points = record["evaluations"]
        raw = b"".join(PAIR.pack(x, y) for x, y in points)
        expected = data[arm].eval_hashes[32*index:32*(index+1)].hex()
        require(index == 0 and record["trace_sha256"] == data[arm].example_decision,
                "example identity or decision hash mismatch")
        require(len(points) == data[arm].calls[index] and
                hashlib.sha256(raw).hexdigest() == record["evaluations_sha256"] == expected,
                "example paid evaluations differ")
        objective, bounds, _, _ = cases.make_case(blocks[n], cell[0], cell[1])
        if arm == CONTROL:
            observed = hashlib.sha256()
            def counted(x):
                y = objective(x)
                observed.update(PAIR.pack(x, y))
                return y
            replayed = run_scout("uniform", counted, bounds, cell[2], capture=True)
            legacy_hash = legacy_trace_digest(replayed["trace"])
            audit_calls = replayed["physical"]
            require(legacy_hash == replayed["trace_sha256"] and observed.hexdigest() == expected
                    and audit_calls == len(points), "annotated legacy replay differs")
        else:
            events = record["decisions"]
            require(b"".join(PAIR.pack(*e[-2:]) for e in events) == raw and
                    trace_digest(arm, bounds, cell[2], events) == record["trace_sha256"],
                    "example decision trail differs")
    return legacy_hash, audit_calls


def verify_stage(stage, folder, previous_centers, selection=None):
    from experiments.allocation_sweep.solver import RULES

    summary_path = folder / "summary.json"
    summary = json.loads(summary_path.read_text())
    blocks, block_hash, cells = new_panel(stage, previous_centers)
    n = len(blocks)
    raw = folder / "trials.csv.gz"
    require(summary["stage"] == stage and summary["errors"] == 0 and
            summary["blocks"] == n and summary["panel_seed"] == STAGES[stage][1], "incorrect stage manifest")
    require(summary["raw_sha256"] == file_hash(raw) and block_hash == summary["blocks_sha256"],
            "dataset or panel digest mismatch")
    sources = summary["source_sha256"]
    required_sources = {"experiments/allocation_sweep/solver.py", "experiments/allocation_sweep/study.py",
                        "spiral_refine.py", "spiral_refine_schedule.py",
                        "experiments/strategy_sweep/panel.py", "experiments/refinement_sweep/cases.py"}
    require(required_sources.issubset(sources), "incomplete source manifest")
    for name, digest in sources.items():
        require(file_hash(ROOT / name) == digest, f"source mismatch: {name}")
    winner = summary["winner"]
    candidates = list(RULES) if stage == "screen" else [winner]
    require(len(RULES) == 36 and CONTROL not in candidates and winner in RULES, "wrong arm set")
    if stage != "screen":
        require(selection is not None and winner == selection[0] and summary["selection_sha256"] == selection[1],
                "winner or selection file differs between stages")
    arms = [CONTROL, *candidates]
    data = {arm: Records(n, cells) for arm in arms}
    lookup = {c: i for i, c in enumerate(cells)}
    all_cases = range(n*len(cells))
    witnesses = []
    with gzip.open(raw, "rt") as stream:
        for row in csv.DictReader(stream):
            b, arm = int(row["block"]), row["arm"]
            cell = row["family"], float(row["width"]), int(row["budget"])
            require(0 <= b < n and cell in lookup and arm in data, "unknown block, cell or route")
            index = b*len(cells) + lookup[cell]
            data[arm].add(index, row, blocks[b], cell)
            if b in (0, n-1) and arm in (CONTROL, winner):
                witnesses.append((arm, row, blocks[b], cell))
    require(summary["rows"] == len(all_cases)*len(arms), "wrong trial count")
    results, comparable, family_hits = {}, {}, {a: {} for a in arms}
    for arm, rows in data.items():
        require(all(rows.calls), f"incomplete factorial: {arm}")
        require(rows.scout_gaps == data[CONTROL].scout_gaps and rows.scout_hashes == data[CONTROL].scout_hashes,
                "ordered scout observations differ between arms")
        comparable[arm] = rows.calls == data[CONTROL].calls
        results[arm] = check_metrics(rows, all_cases, summary["overall"][arm])
        for family in {c[0] for c in cells}:
            indices = [i for i in all_cases if cells[i%len(cells)][0] == family]
            family_hits[arm][family] = check_metrics(
                rows, indices, summary["families"][family][arm])["primary_hits"]
        for i, (f, w, budget) in enumerate(cells):
            check_metrics(rows, range(i, len(all_cases), len(cells)), summary["cells"][f"{f}/{w}/{budget}"][arm])
    audit_calls = sum(replay(*args) for args in witnesses)
    legacy_digest, extra_calls = verify_examples(folder, summary, blocks, cells, data)
    paid = sum(sum(v.calls) for v in data.values())
    require(paid == summary["paid_objective_calls"], "total callbacks mismatch")
    mismatches = {a: sum(x != y for x, y in zip(data[a].calls, data[CONTROL].calls)) for a in candidates}
    require(mismatches == summary["paired_cost_mismatches"], "paired mismatches differ")
    out = dict(stage=stage, rows=summary["rows"], paid=paid, winner=winner, control=results[CONTROL],
               selected=results[winner], binary64_replays=len(witnesses), replay_only_calls=audit_calls + extra_calls,
               legacy_example_decision_sha256=legacy_digest, equal_physical_all_arms=all(comparable.values()))
    if stage == "screen":
        ranking = sorted((a for a in candidates if comparable[a]), key=lambda a: (-results[a]["primary_hits"], -results[a]["strict_hits"],
                                                     results[a]["mean_capped_gap"], a))
        require(ranking == summary["ranked"] and ranking[0] == winner, "selection did not reproduce")
        hashes = {hashlib.sha256(rows.eval_hashes).digest() for a, rows in data.items() if a != CONTROL}
        out["distinct_candidate_evaluation_transcripts"] = len(hashes)
    else:
        paired = paired_inference(data[winner], data[CONTROL], len(cells))
        for name, _ in LEVELS:
            actual, stated = paired[name], summary["paired"][name]
            numbers = zip([actual["gain"], *actual["ci95"]], [stated["gain"], *stated["ci95"]])
            require(all(math.isclose(a, b, abs_tol=1e-13) for a,b in numbers), f"paired interval: {name}")
        counts = {f: family_hits[winner][f] - c for f, c in family_hits[CONTROL].items()}
        diff = results[winner]["primary_hits"] - results[CONTROL]["primary_hits"]
        checks = {"equal_cost_each_pair": comparable[winner]}
        if stage == "confirm":
            checks.update(primary_gain_at_least_one_point=diff*100 >= len(all_cases),
                          primary_lower_above_zero=paired["primary"]["ci95"][0] > 0,
                          family_guard=min(counts.values())*100 >= -2*(n*4))
        else:
            checks.update(primary_within_one_point=diff*100 >= -len(all_cases),
                          family_guard=min(counts.values())*100 >= -5*(n*4))
        success = all(checks.values())
        require(summary["gate"] == {"checks": checks, "passed": success}, "incorrect holdout decision")
        out.update(paired=paired, family_hit_differences=counts, gate_passed=success)
    return out, (winner, file_hash(summary_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("confirm", type=Path, nargs="?")
    parser.add_argument("transfer", type=Path, nargs="?")
    args = parser.parse_args()
    seen = prior_centers()
    output = dict(prior_centers=len(seen), stages=[])
    selection = None
    for stage in STAGES:
        directory = getattr(args, stage)
        if directory is None:
            continue
        report, result = verify_stage(stage, directory, seen, selection)
        if stage == "screen":
            selection = result
        output["stages"].append(report)
    output["new_centers"] = len(seen) - output["prior_centers"]
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
