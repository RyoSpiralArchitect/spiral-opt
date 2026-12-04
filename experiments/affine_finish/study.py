"""Run the single frozen finishing policy and four independent controls on fresh whole blocks."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.affine_finish import common as c, solver
from experiments.gate_sweep import study as original

SPEC = {"affine-a": ("transfer", "affine", 98304, 202612050301),
        "affine-b": ("transfer", "affine", 98304, 202612050302),
        "familiar": ("confirm", "familiar", 32768, 202612050303)}
ROLES = ("legacy", "t2", "t4", "parent", "candidate")
REFS = (*ROLES[:-1], "oracle")
SHAPE = tuple(solver.Valley.__dataclass_fields__)
FIELDS = ("block", "family", "width", "budget", "cutoff", "native", "picked", "prefix_best_x", *SHAPE,
          *(f"{r}_x" for r in ROLES), *(f"{r}_gap" for r in ROLES), "block_sha256")
Z = 2.5758293035489004
SOURCES = (*c.SOURCES, "experiments/affine_finish/__init__.py", "experiments/affine_finish/study.py")


def load_lock(path):
    from experiments.affine_finish import LOCKED_RULE, SELECTION_SHA256
    selection = json.loads(path.read_text())
    c.require(c.sha(path) == SELECTION_SHA256 and selection["winner"] == LOCKED_RULE and
              selection["parameters"] == solver.asdict(solver.RULES[LOCKED_RULE]) and
              selection["sources"] == c.source_hashes(c.SOURCES), "wrong winner or numerical code")
    return LOCKED_RULE


def measured(role, policy, obj, bounds, budget, minimum, scale, witness):
    if role in ("legacy", "t2", "t4"):
        stats, raw, result = original.measure(role, original.FIXED[role], obj, bounds, budget, minimum, scale, witness)
        return raw, result, stats["gap"]
    raw = bytearray()
    best = math.inf
    xbest = None
    def paid(x):
        nonlocal best, xbest
        c.require(bounds[0] <= x <= bounds[1] and len(raw) < 16*budget, "invalid external request")
        y = float(obj(x))
        c.require(math.isfinite(y), "nonfinite external result")
        raw.extend(solver.PAIR.pack(x, y))
        if y < best:
            best, xbest = y, x
        return y
    if role == "parent":
        result = solver.parent.run_locked(paid, bounds, budget, capture=witness)
    else:
        result = solver.run_rule(policy, paid, bounds, budget, capture=witness)
    c.require(len(raw) == 16*budget and budget == result["logical"] == result["physical"] and result["cache_hits"] == 0
              and (xbest,best) == (result["x"],result["fun"]) and solver.sha(raw) == result["evaluations_sha256"],
              "incorrect physical ledger, digest or incumbent")
    return raw, result, c.gap(best, minimum, scale)


def case(block, cell, policy, ledger, witness=False):
    family, width, budget = cell
    obj, bounds, minimum, scale = c.make_case(block, family, width)
    arms = {r:measured(r, policy, obj, bounds, budget, minimum, scale, witness) for r in ROLES}
    pr, pres, _ = arms["parent"]
    cr, result, _ = arms["candidate"]
    decision = result["decision"]
    native, picked = decision["native"], decision["picked"]
    pprefix = pr[:-16]
    cutoff = result["chosen_cutoff"]
    c.require(pprefix == cr[:-16] and cutoff == pres["chosen_cutoff"] and pr == arms["t"+str(cutoff)][0]
              and decision["parent_decision_sha256"] == pres["decision_sha256"] and
              decision["prefix_sha256"] == solver.sha(pprefix) and
              native == solver.PAIR.unpack(pr[-16:])[0] and picked == solver.PAIR.unpack(cr[-16:])[0] and
              all(data.startswith(pr[:(budget-48)*16]) for data,_,_ in arms.values()), "different promised prefixes or offers")
    prefix_best = min(solver.PAIR.iter_unpack(pprefix), key=lambda t:t[1])[0]
    shape = decision["valley"]
    row = dict(block=block["id"], family=family, width=width, budget=budget, cutoff=cutoff, native=native, picked=picked,
               prefix_best_x=prefix_best, block_sha256="", **{k:None if shape is None else shape[k] for k in SHAPE})
    ledger.update(solver.canonical([family, width, budget, cutoff, native, picked])+b"\0")
    example = {"block":block["id"], "family":family, "width":width, "budget":budget, "decision":decision, "arms":{}} if witness else None
    for r,(raw, res, gap) in arms.items():
        row[r+"_x"], row[r+"_gap"] = res["x"], gap
        digest = bytes.fromhex(res["trace_sha256"]) if r != "legacy" else bytes(32)
        ledger.update(struct.pack(">dddI", res["x"], res["fun"], gap, res["physical"]))
        ledger.update(hashlib.sha256(raw).digest())
        ledger.update(digest)
        if witness:
            example["arms"][r] = dict(observations=list(solver.PAIR.iter_unpack(raw)), trace=res.get("trace"),
                                      trace_sha256=res.get("trace_sha256"), evaluations_sha256=solver.sha(raw),
                                      x=res["x"], fun=res["fun"], gap=gap, physical=res["physical"])
    return row, example


def accumulate(rows, counts):
    diffs = Counter()
    for row in rows:
        groups = ("all", row["family"], str(row["budget"]))
        replaced = row["native"] != row["picked"]
        for group in groups:
            counts[group+"/n"] += 1
            counts[group+"/changed"] += replaced
        counts["calls"] += len(ROLES)*row["budget"]
        for name, q in c.LEVELS:
            hits = {r:int(row[r+"_gap"] <= q) for r in ROLES}
            hits["oracle"] = max(hits["t2"], hits["t4"])
            for group in groups:
                prefix = group+"/"+name+"/"
                for r,h in hits.items():
                    counts[prefix+"hits/"+r] += h
                    if r != "candidate":
                        d = hits["candidate"]-h
                        diffs[prefix+r] += d
                        counts[prefix+"saved/"+r] += d > 0
                        counts[prefix+"lost/"+r] += d < 0
    for k,d in diffs.items():
        counts["sq/"+k] += d*d
        counts["nonzero/"+k] += d != 0


def measure_part(folder, start, blocks, domain, policy):
    total = Counter()
    cells = c.expected_cells(domain)
    with c.compressed(folder/"cases.csv.gz") as stream:
        w = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        if start == 0:
            w.writeheader()
        for block in blocks:
            ledger = hashlib.sha256(b"spiral-opt/affine-finish/block/v1\0"+solver.canonical([domain,block,policy])+b"\0")
            rows = []
            for j,cell in enumerate(cells):
                row, example = case(block, cell, policy, ledger, witness=(block["id"] == 0 and j == 0))
                rows.append(row)
                if example:
                    with c.compressed(folder/"example.json.gz") as out:
                        out.write(solver.canonical(example).decode())
            rows[-1]["block_sha256"] = ledger.hexdigest()
            w.writerows(rows)
            accumulate(rows, total)
    return total


def statistics(counts, n, domain):
    out = {}
    grid = c.expected_cells(domain)
    sizes = Counter(f for f,_,_ in grid)
    sizes.update(str(b) for _,_,b in grid)
    sizes["all"] = len(grid)
    for group,m in sizes.items():
        size = n*m
        c.require(counts[group+"/n"] == size, "missing paired observations")
        levels = {}
        for k,_ in c.LEVELS:
            prefix = f"{group}/{k}/"
            hits = {r:counts[prefix+"hits/"+r] for r in (*ROLES,"oracle")}
            pairs = {}
            for r in REFS:
                d = hits["candidate"]-hits[r]
                saved, lost = counts[prefix+"saved/"+r], counts[prefix+"lost/"+r]
                c.require(d == saved-lost, "inconsistent paired hits")
                mean = d/size
                se = math.sqrt((n*counts["sq/"+prefix+r]-d*d)/(n*n*(n-1)))/m
                pairs[r] = dict(net=d, saved=saved, lost=lost, gain=mean, ci99=[mean-Z*se, mean+Z*se],
                                nonzero_blocks=counts["nonzero/"+prefix+r])
            levels[k] = dict(hits=hits, paired=pairs)
        out[group] = dict(cases=size, replacements=counts[group+"/changed"], **levels)
    return out


def run(name, out, workers, selection):
    policy = load_lock(selection)
    split, domain, n, seed = SPEC[name]
    config = dict(stage=name, split=split, domain=domain, blocks=n, seed=seed, winner=policy,
                  selection_sha256=c.sha(selection), sources=c.source_hashes(SOURCES))
    with c.stage(out, config) as identity:
        blocks = c.history.draw(split,n,seed)
        manifest = out/"blocks.json.gz"
        if manifest.exists():
            c.require(c.read_json_gz(manifest) == {domain:blocks}, "resumed parameters differ")
        else:
            temp = out/"blocks.pending.gz"
            if temp.exists():
                temp.unlink()
            with c.compressed(temp) as f:
                f.write(solver.canonical({domain:blocks}).decode())
            temp.replace(manifest)
        parts = c.run_shards(measure_part, out, identity, blocks, (domain,policy), workers)
        counts = Counter()
        for part in parts:
            counts.update(part["counts"])
        groups = statistics(counts, n, domain)
        def lower(q,r):
            return groups["all"][q]["paired"][r]["ci99"][0]
        if domain == "affine":
            checks = {f"strict_vs_{r}":lower("strict",r)>0 for r in ("parent","t4","t2")}
            checks.update({f"coarse_vs_{r}":lower("coarse",r)>-.0001 for r in ("parent","t4")})
            checks["coarse_vs_legacy"] = lower("coarse","legacy")>0
        else:
            checks = {f"{q}_retention_vs_parent":lower(q,"parent")>-.0005 for q,_ in c.LEVELS}
        raw = c.concatenate(out, parts, "cases.csv.gz")
        shutil.copyfile(out/"parts/0000000/example.json.gz", out/"example.json.gz")
        c.require(counts["calls"] == n*16*384*len(ROLES), "wrong total paid budget")
        result = dict(**config, matched_cases=n*16, physical_runs=n*16*len(ROLES), paid_objective_calls=counts["calls"],
                      checks=checks, passed=all(checks.values()), groups=groups, workers=workers, shards=len(parts),
                      raw_sha256=raw, blocks_sha256=c.sha(manifest), example_sha256=c.sha(out/"example.json.gz"),
                      python=platform.python_version(), platform=platform.platform())
        c.write_json(out/"summary.json", result)
        print(name, "complete", n*16, "cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=SPEC)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--selection", type=Path, default=c.RESULTS/"development/selection.json")
    args = parser.parse_args()
    run(args.stage, args.output, args.workers, args.selection)
