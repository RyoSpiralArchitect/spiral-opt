"""Measure observation-only decisions between the two frozen terminal windows."""
import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.gate_sweep import solver
from experiments.terminal_sweep import study as terminal

common = terminal.common
LEGACY, PARENT = terminal.CONTROLS
T2, T4 = "t2-vertex", "t4-vertex"
FIXED = {"legacy": LEGACY, "parent": PARENT, "t2": T2, "t4": T4}
PANELS = {"screen": {"familiar": (4096, 202612049101), "affine": (4096, 202612049102)},
          "confirm": {"familiar": (32768, 202612049103)}, "transfer": {"affine": (16384, 202612049104)}}
SOURCES = (*terminal.SOURCES, "experiments/gate_sweep/solver.py", "experiments/gate_sweep/study.py")
LEVELS = {"primary": common.PRIMARY, "strict": common.STRICT}
Z95 = 1.959963984540054
MARGIN = .0005
ROW = ("domain", "block", "family", "width", "budget", "features", "early_mask", "selected_cutoff",
       "scout_sha256", "prefix_sha256", "decision_sha256", "branch_trace_sha256")
OUTCOME = ("x", "fun", "gap", "physical", "eval_sha256", "trace_sha256")
RULE_IDS = tuple(sorted(solver.RULES))


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def roles(winner):
    return FIXED if winner is None else {**FIXED, "winner": winner}


def blocks_for(stage):
    panels = {}
    for domain, (n, seed) in PANELS[stage].items():
        split = "transfer" if domain == "affine" else "confirm"
        with patch.dict(common.cases.SIZES, {split: n}), patch.dict(common.cases.SPLIT_SEEDS, {split: seed}):
            panels[domain] = common.cases.make_blocks(split)
    return panels


def measure(role, arm, objective, bounds, budget, minimum, scale, capture):
    paid = bytearray()
    best, xbest = math.inf, None
    def counted(x):
        nonlocal best, xbest
        require(bounds[0] <= x <= bounds[1] and len(paid) < budget*16, "invalid callback")
        y = float(objective(x))
        require(math.isfinite(y), "nonfinite observation")
        paid.extend(common.PAIR.pack(x,y))
        if y < best:
            best, xbest = y, x
        return y
    if role == "legacy":
        result = terminal.run_schedule(arm, counted, bounds, budget)
        explore, polish = result["infill_calls"], result["refinement_calls"]
    else:
        kernel = terminal.relief if role == "parent" else solver if role == "winner" else terminal.solver
        result = kernel.run_rule(arm, counted, bounds, budget, capture=capture)
        explore, polish = result["explore_calls"], result["polish_calls"]
    cost = len(paid)//16
    require(cost == result["logical"] == result["physical"] == budget and
            result["cache_hits"] == 0 and result["scout_calls"] == budget-48 and
            result["scout_calls"]+explore+polish == cost and min(explore,polish) >= 0, "bad paid ledger")
    require(common.PAIR.pack(best, xbest) == common.PAIR.pack(result["fun"], result["x"]), "incorrect returned observation")
    hash_xy = digest(paid)
    if role != "legacy":
        require(result["evaluations_sha256"] == hash_xy and len(bytes.fromhex(result["trace_sha256"])) == 32,
                "invalid trace digest")
    if role in ("t2", "t4"):
        k = 2 if role == "t2" else 4
        require(result["terminal_calls"] == k and result["prefix_sha256"] == digest(paid[:(budget-k)*16]),
                "fixed cutoff ledger")
    summary = dict(x=xbest, fun=best, gap=common.gap(best, minimum, scale), physical=cost,
                   eval_sha256=hash_xy, trace_sha256=result.get("trace_sha256",""))
    return summary, paid, result


def execute(job):
    domain, block, winner = job
    arms = roles(winner)
    rows, example = [], None
    design = terminal.cells_for(domain)
    for cell in design:
        family, width, budget = cell
        objective, bounds, minimum, scale = common.cases.make_case(block, family, width)
        capture = block["id"] == 0 and cell == design[0]
        row = dict(domain=domain, block=block["id"], family=family, width=width, budget=budget,
                   early_mask="", selected_cutoff="", decision_sha256="", branch_trace_sha256="")
        paid, results, fixed = {}, {}, {}
        for role, arm in arms.items():
            fixed[role], paid[role], results[role] = measure(role, arm, objective, bounds, budget, minimum, scale, capture)
            row.update({f"{role}_{k}":v for k,v in fixed[role].items()})
        scout_end = (budget-48)*16
        scout = paid["parent"][:scout_end]
        require(all(data[:scout_end] == scout for data in paid.values()), "different scouts")
        prefix = paid["parent"][:(budget-4)*16]
        require(all(paid[r][:len(prefix)] == prefix for r in arms if r != "legacy"), "different gate prefixes")
        require(paid["t2"][:-32] == paid["parent"][:-32], "t2 diverged before its frozen switch")
        observes = solver.features(list(common.PAIR.iter_unpack(prefix)), bounds)
        row.update(scout_sha256=digest(scout), prefix_sha256=digest(prefix), features=canonical(observes))
        if winner is None:
            mask = 0
            for i, rule_id in enumerate(RULE_IDS):
                cutoff = solver.choose_cutoff(rule_id, observes)
                require(cutoff in (2, 4), "invalid cutoff")
                if cutoff == 4:
                    mask |= 1 << i
            row["early_mask"] = format(mask,"x")
        else:
            cutoff = solver.choose_cutoff(winner, observes)
            require(cutoff in (2,4), "invalid winner cutoff")
            branch = "t4" if cutoff == 4 else "t2"
            res = results["winner"]
            require(paid["winner"] == paid[branch] and
                    res["chosen_cutoff"] == cutoff and res["gate_prefix_sha256"] == row["prefix_sha256"] and
                    canonical(res["features"]) == row["features"], "deployed gate disagrees with measured action")
            decision = solver.decision_digest(winner, row["prefix_sha256"], observes, cutoff)
            branch_trace = fixed[branch]["trace_sha256"]
            require(decision == res["decision_sha256"] and branch_trace == res["branch_trace_sha256"] and
                    solver.trace_digest(decision,branch_trace) == res["trace_sha256"], "gate decision digest mismatch")
            row.update(selected_cutoff=cutoff, decision_sha256=decision, branch_trace_sha256=branch_trace)
        if capture:
            example = dict(domain=domain, block=block["id"], family=family, width=width, budget=budget, arms={})
            for role, arm in arms.items():
                events = results[role].get("trace")
                if role != "legacy":
                    require(len(events) == budget and
                            b"".join(common.PAIR.pack(*e[-2:]) for e in events) == paid[role], "witness mismatch")
                example["arms"][role] = dict(arm=arm, observations=list(common.PAIR.iter_unpack(paid[role])),
                                             decisions=events, **fixed[role])
        rows.append(row)
    return rows, example


def counters(ids):
    return {a:dict(rows=0,primary_hits=0,strict_hits=0,early_choices=0) for a in ids}


def add(table, arm, primary, strict, early):
    v = table[arm]
    v["rows"] += 1
    v["primary_hits"] += primary
    v["strict_hits"] += strict
    v["early_choices"] += early


def rates(tables):
    for table in tables.values():
        for v in table.values():
            v["target_rate"] = v["primary_hits"]/v["rows"]
            v["strict_rate"] = v["strict_hits"]/v["rows"]
    return tables


def ranking(domains):
    # Integer arithmetic, using the equal size of the two developmental panels.
    sizes = {d[T2]["rows"] for d in domains.values()}
    require(len(domains) == 2 and len(sizes) == 1, "screen domains must be balanced")
    n = sizes.pop()
    keys, eligible, constants = {}, [], []
    for a in RULE_IDS:
        early = sum(d[a]["early_choices"] for d in domains.values())
        if early in (0,2*n):
            constants.append(a)
            continue
        penalty, strict, coarse = 0, [], 0
        for d in domains.values():
            hits = d[a]["primary_hits"]
            penalty = max(penalty, 2000*(d[LEGACY]["primary_hits"]-hits),
                          2000*(d[PARENT]["primary_hits"]-hits), 2000*(d[T2]["primary_hits"]-hits)-n)
            strict.append(d[a]["strict_hits"]-d[T2]["strict_hits"])
            coarse += hits-d[T2]["primary_hits"]
        keys[a] = (penalty,-min(strict),-sum(strict),-coarse,a)
        if penalty == 0:
            eligible.append(a)
    ranked = sorted(keys,key=keys.get)
    return ranked, sorted(eligible,key=keys.get), constants


def load_lock(path, expected, sources):
    require(path is not None and expected and common.sha(path)==expected, "selection digest does not match lock")
    s = json.loads(path.read_text())
    require(s["stage"] == "screen" and s["errors"]==0 and not s["interrupted"] and
            s["source_sha256"] == sources and s["rule_ids"]==list(RULE_IDS) and
            s["matched_cases"] == sum(n for n,_ in PANELS["screen"].values())*16, "invalid screen source or rows")
    ranked, eligible, constants = ranking(s["domains"])
    require(ranked and ranked==s["ranked"] and eligible==s["eligible"] and constants==s["constant_rules"] and
            s["fallback"]==(not eligible) and ranked[0]==s["winner"], "invalid screen ranking")
    return ranked[0]


def estimate(deltas):
    # One integer delta in [-16,16] per matched block, divided by 16 for a hit rate.
    n, total = len(deltas), sum(deltas)
    sq = sum(d*d for d in deltas)
    estimate = total/(16*n)
    se = math.sqrt((n*sq-total**2)/(n*n*(n-1)))/16
    return dict(gain=estimate, ci95=[estimate-Z95*se,estimate+Z95*se],
                nonzero_blocks=sum(d!=0 for d in deltas))


def gates(paired):
    checks = dict(equal_cost_and_trace=True,
                  strict_lower_positive_vs_t2=paired[T2]["strict"]["ci95"][0] > 0,
                  primary_lower_positive_vs_legacy=paired[LEGACY]["primary"]["ci95"][0] > 0,
                  primary_at_least_parent=paired[PARENT]["primary"]["gain"] >= 0,
                  primary_lower_above_margin_vs_t2=paired[T2]["primary"]["ci95"][0] > -MARGIN)
    return dict(checks=checks,passed=all(checks.values()))


def run(stage, output, workers, selection=None, selection_sha256=None):
    require(workers > 0 and (stage!="screen" or (selection is None and selection_sha256 is None)), "invalid options")
    sources = {p:common.sha(ROOT/p) for p in SOURCES}
    winner = None if stage=="screen" else load_lock(selection,selection_sha256,sources)
    arms = roles(winner)
    ids = (*FIXED.values(), *(RULE_IDS if winner is None else (winner,)))
    panels = blocks_for(stage)
    centers = [b["center"] for blocks in panels.values() for b in blocks]
    require(len(centers)==len(set(centers)), "center overlap inside stage")
    jobs = [(d,b,winner) for d,blocks in panels.items() for b in blocks]
    output.mkdir(parents=True,exist_ok=False)
    manifest = canonical(panels)
    with common.compressed(output/"blocks.json.gz") as f:
        f.write(manifest)
    domains = {d:counters(ids) for d in panels}
    families = {family:counters(ids) for d in panels for family,_,_ in terminal.cells_for(d)}
    vectors = {(arm,level):[] for arm in FIXED.values() for level in LEVELS}
    actions = {a:Counter() for a in ("overall",*families)}
    opportunities = {d:Counter() for d in panels}
    examples = {}
    total = cost = 0
    interrupted = None
    raw = output/"cases.csv.gz"
    fields = (*ROW,*(role+"_"+k for role in arms for k in OUTCOME))
    try:
        with common.compressed(raw) as f, ProcessPoolExecutor(max_workers=workers) as pool:
            writer = csv.DictWriter(f,fields,lineterminator="\n")
            writer.writeheader()
            window = max(16,workers*8)
            for offset in range(0,len(jobs),window):
                batch = jobs[offset:offset+window]
                for j,(rows,example) in enumerate(pool.map(execute,batch),offset+1):
                    domain, block, _ = jobs[j-1]
                    cells = terminal.cells_for(domain)
                    require(len(rows)==len(cells)==16, "missing cells")
                    if example:
                        examples[domain] = example
                    sums = Counter()
                    for row,cell in zip(rows,cells):
                        family, width, budget = cell
                        require((row["domain"],row["block"],row["family"],row["width"],row["budget"]) ==
                                (domain,block["id"],family,width,budget), "unexpected case order")
                        writer.writerow(row)
                        total += 1
                        cost += sum(row[r+"_physical"] for r in arms)
                        by_arm = {}
                        for role,a in arms.items():
                            gap = row[role+"_gap"]
                            p,s = gap <= common.PRIMARY,gap <= common.STRICT
                            by_arm[a] = p,s
                            early = role=="t4" or (role=="winner" and row["selected_cutoff"]==4)
                            for table in (domains[domain],families[family]):
                                add(table,a,p,s,early)
                        if by_arm[T4][1] != by_arm[T2][1]:
                            key = "strict_t4_only" if by_arm[T4][1] else "strict_t2_only"
                            opportunities[domain][key] += 1
                        if winner is None:
                            mask = int(row["early_mask"],16)
                            for i,a in enumerate(RULE_IDS):
                                early = bool(mask & (1<<i))
                                p,s = by_arm[T4 if early else T2]
                                for table in (domains[domain],families[family]):
                                    add(table,a,p,s,early)
                        else:
                            for ref in FIXED.values():
                                for k,level in enumerate(LEVELS):
                                    sums[ref,level] += int(by_arm[winner][k])-int(by_arm[ref][k])
                            if row["selected_cutoff"]==4 and by_arm[T4][1] != by_arm[T2][1]:
                                key = "selected_rescues" if by_arm[T4][1] else "selected_losses"
                                for bucket in ("overall",family):
                                    actions[bucket][key] += 1
                    if winner:
                        for k,deltas in vectors.items():
                            deltas.append(sums[k])
                    if j % max(1,len(jobs)//16)==0:
                        print(f"{stage} {j}/{len(jobs)} blocks, {total} matched cases",flush=True)
    except Exception as exc:
        interrupted = f"{type(exc).__name__}: {exc}"
    exfile = output/"examples.json.gz"
    with common.compressed(exfile) as f:
        f.write(canonical(examples))
    complete = total==16*len(jobs) and not interrupted and set(examples)==set(panels)
    summary = dict(stage=stage, blocks=len(jobs), domain_blocks={d:len(bs) for d,bs in panels.items()},
                   seeds={d:seed for d,(_,seed) in PANELS[stage].items()}, source_sha256=sources,
                   blocks_sha256=digest(manifest.encode()), raw_sha256=common.sha(raw), examples_sha256=common.sha(exfile),
                   selection_sha256=selection_sha256, rule_ids=RULE_IDS, primary=common.PRIMARY,strict=common.STRICT,
                   matched_cases=total,physical_runs=total*len(arms),paid_objective_calls=cost,
                   offline_policy_scores=total*len(RULE_IDS) if stage=="screen" else 0,
                   common_prefix_case_checks=total, deployed_identity_checks=total if winner else 0,
                   errors=int(not complete),interrupted=interrupted,workers=workers,python=platform.python_version(),
                   platform=platform.platform(), strict_opportunities={d:{key:c[key] for key in ("strict_t4_only","strict_t2_only")}
                                                                     for d,c in opportunities.items()})
    if complete:
        summary.update(domains=rates(domains),families=rates(families))
        if stage=="screen":
            ranked,eligible,constants = ranking(domains)
            summary.update(winner=ranked[0] if ranked else None,ranked=ranked,eligible=eligible,
                           fallback=not eligible,constant_rules=constants)
        else:
            paired = {a:{level:estimate(vectors[a,level]) for level in LEVELS} for a in FIXED.values()}
            summary.update(winner=winner,paired=paired,gate=gates(paired),
                           strict_switches={scope:{key:c[key] for key in ("selected_rescues","selected_losses")}
                                            for scope,c in actions.items()})
    else:
        summary["gate"] = dict(passed=False,reason="incomplete measurement")
    with (output/"summary.json").open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    require(complete and summary.get("winner"),f"invalid result: {interrupted or 'no ranked rule'}")
    print(f"{stage} complete: {total} cases, {summary['physical_runs']} runs, {cost} paid evaluations",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=PANELS)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--selection",type=Path)
    p.add_argument("--selection-sha256")
    args=p.parse_args()
    run(args.stage,args.output,args.workers,args.selection,args.selection_sha256)
