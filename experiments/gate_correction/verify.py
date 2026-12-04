"""Independently re-score every stored observation and replay a stratified sample of whole blocks."""
import argparse
from array import array
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments import gate_correction as new_gate
from experiments.gate_correction import fit, solver, study
from experiments.gate_sweep import followup as old_gate
from experiments.gate_sweep import verify as past
from experiments.gate_sweep.followup import verify as geometry

SPEC = {"confirm": ("familiar", 327680, 202612050101), "transfer": ("affine", 65536, 202612050102)}
FIXED = tuple(past.ROLES)
ROLES = (*FIXED, "previous", "candidate")
LEVELS = {"primary": .01, "strict": .001}
Z = 2.5758293035489004
SIGNALS = ("best_age", "flat_steps", "gain_share4", "isolation", "resolution", "shoulder", "spacing_balance", "vertex_gain")
require = past.require
sha = past.old.file_hash


def reconcile_blocks(path, stage, domain, count, seed, seen):
    blocks = past.decompress_json(path)
    require(set(blocks) == {domain}, "wrong block domain")
    records = blocks[domain]
    require(records == past.old.archived_draws(count, seed, stage), "seed does not reproduce the parameters")
    centers = {b["center"] for b in records}
    require(len(centers) == count and seen.isdisjoint(centers), "repeated parameter center")
    seen.update(centers)
    return records


def historical_centers():
    seen = geometry.prepare_centers()
    for stage, (domain, count, seed) in geometry.SPEC.items():
        reconcile_blocks(fit.HISTORY/"followup"/stage/"blocks.json.gz", stage, domain, count, seed, seen)
    require(len(seen) == 198592, "incorrect historical sample count")
    return seen


def decisions(f):
    early = (f["gain_share4"] >= .5 and f["shoulder"] >= .25) or (f["resolution"] <= 1/32 and f["isolation"] >= .5)
    if early:
        return 4, 2 if f["spacing_balance"] <= .25 and f["vertex_gain"] >= 1/256 else 4
    return 2, 4 if f["best_age"] <= 16 and f["flat_steps"] <= .5 else 2


def replay_cell(row, family, width, budget, block, ledger, j, witness):
    obj, bounds, minimum, scale = past.cases.make_case(block, family, width)
    histories, results = {}, {}
    for role in ROLES:
        observed = []
        def pay(x):
            y = obj(x)
            observed.append((x, y))
            return y
        if role == "legacy":
            result = past.run_schedule(past.ROLES[role], pay, bounds, budget)
        elif role in ("previous", "candidate"):
            gate = old_gate if role == "previous" else new_gate
            result = gate.run_locked(pay, bounds, budget, capture=True)
        else:
            engine = past.relief if role == "parent" else past.fixed
            result = engine.run_rule(past.ROLES[role], pay, bounds, budget, capture=True)
        raw = b"".join(struct.pack(">dd", x, y) for x, y in observed)
        histories[role], results[role] = raw, result
        require(len(observed) == budget == result["physical"] == result["logical"] and result["cache_hits"] == 0,
                "replayed budget or paid ledger mismatch")
        winner = min(observed, key=lambda pair: pair[1])
        gap = max(0., (winner[1] - minimum)/scale)
        require((result["x"], result["fun"]) == winner and gap == float(row[role+"_gap"]), "replayed outcome mismatch")
        key = role if role in FIXED else "t"+row[role+"_cutoff"]
        require(winner == (float(row[key+"_x"]), float(row[key+"_fun"])), "replayed point differs")
        if role != "legacy":
            require(result["evaluations_sha256"] == hashlib.sha256(raw).hexdigest(), "evaluation digest mismatch")
        if witness is not None:
            saved = witness["arms"][role]
            require(saved == dict(observations=[list(v) for v in observed],
                                  decisions=[list(v) for v in result["trace"]] if result.get("trace") is not None else None,
                                  x=winner[0], fun=winner[1], gap=gap, physical=budget,
                                  eval_sha256=hashlib.sha256(raw).hexdigest(), trace_sha256=result.get("trace_sha256", "")),
                    "archived observation and decision witness differs")
    prefix = histories["parent"][:-64]
    require(all(v.startswith(histories["parent"][:16*(budget-48)]) for v in histories.values()) and
            all(histories[k].startswith(prefix) for k in ROLES if k != "legacy") and
            histories["t2"][:-32] == histories["parent"][:-32], "replayed common prefix differs")
    f = solver.features(list(struct.iter_unpack(">dd", prefix)), bounds)
    old, new = decisions(f)
    require(all(f[k] == float(row[k]) for k in SIGNALS) and (old, new) ==
            (int(row["previous_cutoff"]), int(row["candidate_cutoff"])), "measurements or decisions differ")
    if witness is not None:
        require((witness["features"], witness["previous_cutoff"], witness["candidate_cutoff"]) == (f, old, new),
                "witness decisions differ")
    prefix_hash = hashlib.sha256(prefix).digest()
    for role, arm, decision, names in (("previous", old_gate.LOCKED_RULE, old, solver.original.FEATURE_NAMES),
                                        ("candidate", new_gate.LOCKED_RULE, new, solver.FEATURE_NAMES)):
        k = "t"+str(decision)
        r = results[role]
        h = hashlib.sha256(b"spiral-opt/gate-sweep/decision/v1\0"+arm.encode("ascii")+b"\0"+prefix_hash+bytes([decision]))
        for signal in names:
            h.update(signal.encode("ascii")+b"\0"+struct.pack(">d", f[signal]))
        branch = results[k]["trace_sha256"]
        trace = hashlib.sha256(b"spiral-opt/gate-sweep/trace/v1\0"+h.digest()+bytes.fromhex(branch)).hexdigest()
        require(histories[role] == histories[k] and r["chosen_cutoff"] == decision and r["trace"] == results[k]["trace"]
                and r["features"] == {key: f[key] for key in names} and r["gate_prefix_sha256"] == prefix_hash.hex()
                and r["decision_sha256"] == h.hexdigest() and r["branch_trace_sha256"] == branch and r["trace_sha256"] == trace
                and r["replayed_prefix_calls"] == (budget-4 if decision == 4 else 0), "paid branch or decision digest differs")
    ledger.update(struct.pack(">IdIBB", j, width, budget, old, new))
    ledger.update(prefix_hash)
    for role in ROLES:
        r = results[role]
        ledger.update(struct.pack(">dddI", r["x"], r["fun"], float(row[role+"_gap"]), budget))
        ledger.update(hashlib.sha256(histories[role]).digest())
        ledger.update(bytes(32) if role == "legacy" else bytes.fromhex(r["trace_sha256"]))


def replay_block(rows, cells, domain, block, witness):
    identity = json.dumps([domain, block, new_gate.LOCKED_RULE], sort_keys=True, separators=(",", ":"), allow_nan=False)
    ledger = hashlib.sha256(b"spiral-opt/gate-correction/block/v1\0"+identity.encode()+b"\0")
    for j, (row, (family, width, budget)) in enumerate(zip(rows, cells, strict=True)):
        replay_cell(row, family, width, budget, block, ledger, j, witness if j == 0 else None)
    require(ledger.hexdigest() == rows[-1]["block_sha256"], "whole-block commitment differs")


def check_rates(vectors, summary, n):
    for (r, k), v in vectors.items():
        saved = summary["paired"][r][k]
        mean = statistics.mean(v)/16
        half = Z*statistics.stdev(v)/(16*math.sqrt(n))
        require((sum(v), sum(x != 0 for x in v)) == (saved["net_hits"], saved["nonzero_blocks"]) and
                max(abs(a-b) for a, b in zip((mean, mean-half, mean+half), (saved["gain"], *saved["ci99"]))) < 1e-14,
                "paired block confidence interval differs")
    paired = summary["paired"]
    def lower(r, k):
        return paired[r][k]["ci99"][0]
    checks = dict(strict_vs_previous=lower("previous", "strict") > 0, strict_vs_t2=lower("t2", "strict") > 0,
                  coarse_vs_previous=lower("previous", "primary") > -.0001, coarse_vs_t2=lower("t2", "primary") > -.0005,
                  coarse_vs_legacy=lower("legacy", "primary") > 0, coarse_vs_parent=paired["parent"]["primary"]["net_hits"] >= 0)
    require(checks == summary["checks"] and all(checks.values()) == summary["passed"], "decision thresholds differ")


def audit_stage(root, stage, seen, replay_all=False):
    folder = root/stage
    domain, n, seed = SPEC[stage]
    summary = json.loads((folder/"summary.json").read_text())
    require((summary["stage"], summary["domain"], summary["blocks"], summary["seed"], summary["errors"]) ==
            (stage, domain, n, seed, 0) and summary["source_sha256"] == {f: sha(ROOT/f) for f in study.SOURCES}
            and summary["winner"] == new_gate.LOCKED_RULE and summary["selection_sha256"] == study.LOCK, "wrong study or source")
    for name, field in (("blocks.json.gz", "blocks_sha256"), ("cases.csv.gz", "raw_sha256"), ("example.json.gz", "example_sha256")):
        require(sha(folder/name) == summary[field], "artifact hash differs: "+name)
    blocks = reconcile_blocks(folder/"blocks.json.gz", stage, domain, n, seed, seen)
    witness = past.decompress_json(folder/"example.json.gz")
    cells = past.expected_cells(domain)
    require((witness["domain"], witness["block"], witness["family"], witness["width"], witness["budget"]) ==
            (domain, 0, *cells[0]) and set(witness["arms"]) == set(ROLES), "invalid witness identity")
    vectors = {(r, k): array("b") for r in ROLES[:-1] for k in LEVELS}
    hits = {r: Counter() for r in ROLES}
    routing, diagnostics = defaultdict(Counter), defaultdict(Counter)
    replay_ids = set()
    witnessed = set()
    regular = {(n-1)*i//16 for i in range(17)}
    paid = total = 0
    with gzip.open(folder/"cases.csv.gz", "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        require(len(reader.fieldnames) == len(set(reader.fieldnames)) and set(reader.fieldnames) ==
                {"block", "family", "width", "budget", "previous_cutoff", "candidate_cutoff", "block_sha256", *SIGNALS,
                 *(r+"_gap" for r in ROLES), *(r+"_"+k for r in FIXED for k in ("x", "fun"))}, "wrong CSV schema")
        for i, block in enumerate(blocks):
            batch = []
            block_hits = {k: [0]*len(ROLES) for k in LEVELS}
            sample = replay_all or i in regular
            for j, (family, width, budget) in enumerate(cells):
                row = next(reader)
                batch.append(row)
                require((int(row["block"]), row["family"], float(row["width"]), int(row["budget"])) ==
                        (block["id"], family, width, budget), "missing or reordered case")
                require(past.old.check_digest(row["block_sha256"]) if j == 15 else row["block_sha256"] == "",
                        "missing or misplaced block commitment")
                features = {k: float(row[k]) for k in SIGNALS}
                old, new = decisions(features)
                require(all(math.isfinite(v) for v in features.values()) and
                        (old, new) == (int(row["previous_cutoff"]), int(row["candidate_cutoff"])), "route differs")
                objective, bounds, minimum, scale = past.cases.make_case(block, family, width)
                gaps = []
                for r in FIXED:
                    x, y, g = (float(row[r+"_"+k]) for k in ("x", "fun", "gap"))
                    native = (y-minimum)/scale
                    require(bounds[0] <= x <= bounds[1] and y == objective(x) and math.isfinite(native)
                            and native >= -1e-11 and g == max(0., native), "invalid recorded x, value or gap")
                    gaps.append(g)
                for r, cutoff in (("previous", old), ("candidate", new)):
                    require(row[r+"_gap"] == row["t"+str(cutoff)+"_gap"], "selected branch gap differs")
                    gaps.append(float(row[r+"_gap"]))
                for k, threshold in LEVELS.items():
                    counts = block_hits[k]
                    for index, gap in enumerate(gaps):
                        counts[index] += gap <= threshold
                t2, t4, hp, hc = (g <= .001 for g in gaps[2:])
                delta = hc-hp
                route = f"{old}to{new}"
                for label in ("all", family, route):
                    entry = routing[label]
                    entry["cases"] += 1
                    entry["rescues"] += delta > 0
                    entry["losses"] += delta < 0
                    entry["changed"] += old != new
                for label in ("all", family, str(budget)):
                    entry = diagnostics[label]
                    entry["t2_only"] += t2 and not t4
                    entry["t4_only"] += t4 and not t2
                    entry["attainable_extra_over_candidate"] += (t2 or t4) and not hc
                    entry["candidate_minus_t4"] += hc-t4
                    entry["candidate_minus_previous"] += delta
                category = (route, delta, t4-t2)
                if category not in witnessed:
                    sample = True
                    witnessed.add(category)
                paid += len(ROLES)*budget
                total += 1
            for k, counts in block_hits.items():
                for r, count in zip(ROLES, counts):
                    hits[r][k] += count
                    if r != "candidate":
                        vectors[r, k].append(counts[-1]-count)
            if sample:
                replay_block(batch, cells, domain, block, witness if i == 0 else None)
                replay_ids.add(i)
        require(next(reader, None) is None, "unaccounted cases")
    require(hits == summary["hits"] and routing == summary["routing"] and total == n*16 == summary["matched_cases"]
            and total*len(ROLES) == summary["physical_runs"] and paid == summary["paid_objective_calls"], "totals differ")
    check_rates(vectors, summary, n)
    return dict(stage=stage, centers=n, matched_cases=total, physical_runs=total*len(ROLES), paid_objective_calls=paid,
                strict_two_action_outcomes=diagnostics, replayed_blocks=sorted(replay_ids), replayed_cases=len(replay_ids)*16,
                replayed_runs=len(replay_ids)*16*len(ROLES), raw_sha256=summary["raw_sha256"],
                metadata_sha256=sha(folder/"summary.json"), passed=summary["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="confirm/ and transfer/ each containing raw cases, drawn blocks, witness and summary")
    parser.add_argument("--replay-all", action="store_true")
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    if fit.load_lock(study.SELECTION, study.LOCK) != new_gate.LOCKED_RULE:
        raise ValueError("opt-in implementation differs from the frozen study")
    seen = historical_centers()
    initial = len(seen)
    results = [audit_stage(args.results, stage, seen, args.replay_all) for stage in SPEC]
    output = json.dumps(dict(historical_centers=initial, fresh_centers=len(seen)-initial, distinct_centers=len(seen),
                             stages=results, source_sha256=sha(Path(__file__)), selection_sha256=study.LOCK,
                             replay_all=args.replay_all, python=platform.python_version(), platform=platform.platform()), indent=2)
    if args.write:
        with args.write.open("x") as out:
            out.write(output+"\n")
    print(output)
