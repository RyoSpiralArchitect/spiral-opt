"""Measure five independently paid optimizers on four prespecified panels."""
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
from experiments import affine_finish
from experiments.affine_finish import common as c, study as previous
from experiments.flank_gate import development, solver

SPEC = {"affine-a": ("transfer", "affine", 131072, 202612050501),
        "affine-b": ("transfer", "affine", 131072, 202612050502),
        "familiar-a": ("confirm", "familiar", 131072, 202612050503),
        "familiar-b": ("confirm", "familiar", 131072, 202612050504)}
ROLES = ("t2", "t4", "parent", "v", "gate")
REFS = ROLES[:-1]
BASE = ("block","family","width","budget","cutoff","allow_v","prefix_best_x","native","v_last")
OUTCOMES = ("t2_x","t4_x","v_x","t2_gap","t4_gap","v_gap","block_sha256")
SOURCES = (*development.SOURCES, "experiments/flank_gate/__init__.py", "experiments/flank_gate/study.py")
RESULTS = Path(__file__).with_name("results")
F = solver.finish
Z = 2.5758293035489004


def active(policy):
    return tuple(sorted({k for group in solver.parse(policy) for k,_,_ in group}))


def load_lock(selection):
    from experiments.flank_gate import LOCKED_RULE, SELECTION_SHA256
    meta = json.loads(selection.read_text())
    c.require(c.sha(selection)==SELECTION_SHA256 and meta["winner"]==LOCKED_RULE and
              meta["sources"]==c.source_hashes(development.SOURCES) and
              meta["clauses"]==json.loads(json.dumps(solver.parse(LOCKED_RULE))), "selection or numerical source differs")
    return LOCKED_RULE


def run_gate(policy, obj, bounds, budget, minimum, scale, witness):
    raw = bytearray()
    best_x = None
    best = math.inf
    def pay(x):
        nonlocal best, best_x
        c.require(bounds[0] <= x <= bounds[1] and len(raw)<budget*16, "out-of-contract request")
        y = float(obj(x))
        c.require(math.isfinite(y), "nonfinite objective")
        raw.extend(F.PAIR.pack(x,y))
        if y < best:
            best, best_x = y,x
        return y
    res = solver.run_rule(policy, pay, bounds, budget, capture=witness)
    c.require(budget == len(raw)//16 == res["physical"] == res["logical"] and res["cache_hits"]==0 and
              (best_x,best)==(res["x"],res["fun"]) and F.sha(raw)==res["evaluations_sha256"], "gate ledger differs")
    return raw, res, c.gap(best,minimum,scale)


def certified(res, raw, upstream, prefix_hash):
    decision = res["decision"]
    digest = hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+F.canonical(decision)).digest()
    c.require(decision["parent_decision_sha256"]==upstream and decision["prefix_sha256"]==prefix_hash and
              decision["picked"]==F.PAIR.unpack_from(raw,len(raw)-16)[0] and res["decision_sha256"]==digest.hex() and
              res["trace_sha256"]==F.sha(b"spiral-opt/affine-finish/run/v1\0"+bytes.fromhex(res["evaluations_sha256"])+digest),
              "invalid prefix, decision or trace hash")
    return decision


def case(block, cell, policy, ledger, witness=False):
    family,width,budget = cell
    obj,bounds,minimum,scale = c.make_case(block,family,width)
    measured = {r:previous.measured("candidate" if r=="v" else r, affine_finish.LOCKED_RULE,
                                    obj,bounds,budget,minimum,scale,witness) for r in REFS}
    measured["gate"] = run_gate(policy,obj,bounds,budget,minimum,scale,witness)
    parent,pres,_ = measured["parent"]
    vraw,vres,_ = measured["v"]
    raw,res,_ = measured["gate"]
    prefix = parent[:-16]
    digest = F.sha(prefix)
    gd = certified(res,raw,pres["decision_sha256"],digest)
    vd = certified(vres,vraw,pres["decision_sha256"],digest)
    native = F.PAIR.unpack_from(parent,len(parent)-16)[0]
    v = vd["picked"]
    cutoff = pres["chosen_cutoff"]
    shape = gd["valley"]
    groups = solver.parse(policy)
    vote = shape is not None and any(all(shape[k]>=t if op=="ge" else shape[k]<=t for k,op,t in group) for group in groups)
    c.require(cutoff==res["chosen_cutoff"]==vres["chosen_cutoff"] and parent==measured["t"+str(cutoff)][0] and
              prefix==vraw[:-16]==raw[:-16] and native==gd["native"]==vd["native"] and
              raw==(vraw if vote else parent) and all(buf.startswith(parent[:16*(budget-48)]) for buf,_,_ in measured.values()),
              "inconsistent physical forks")
    px = min(F.PAIR.iter_unpack(prefix),key=lambda t:t[1])[0]
    row = dict(block=block["id"],family=family,width=width,budget=budget,cutoff=cutoff,allow_v=int(vote),
               prefix_best_x=px,native=native,v_last="" if native==v else v,block_sha256="",
               **{k:None if shape is None else shape[k] for k in active(policy)})
    ledger.update(F.canonical([family,width,budget,cutoff,int(vote),native,v,gd["picked"]])+b"\0")
    ref_x = {px:"p",native:"n"}
    ref_x.setdefault(v,"v")
    ref_gap = {}
    gaps = {}
    example = dict(block=block["id"],family=family,width=width,budget=budget,vote=vote,
                   decisions={"gate":gd,"v":vd},arms={}) if witness else None
    for r,(buf,result,gap) in measured.items():
        x = result["x"]
        if r in ("t2","t4","v"):
            row[r+"_x"] = ref_x.get(x,x)
            row[r+"_gap"] = ref_gap.get(gap,gap)
            ref_x.setdefault(x,r)
            ref_gap.setdefault(gap,r)
        gaps[r] = gap
        ledger.update(struct.pack(">dddI",x,result["fun"],gap,result["physical"]))
        ledger.update(hashlib.sha256(buf).digest())
        ledger.update(bytes.fromhex(result["trace_sha256"]))
        if witness:
            example["arms"][r] = dict(observations=list(F.PAIR.iter_unpack(buf)),x=x,fun=result["fun"],gap=gap,
                                       trace_sha256=result["trace_sha256"],evaluations_sha256=F.sha(buf))
    return row,gaps,example


def accumulate(rows, totals):
    deltas = Counter()
    for row,gaps in rows:
        groups = ("all",row["family"],str(row["budget"]))
        for g in groups:
            totals[g+"/cases"]+=1
            totals[g+"/allow_v"]+=row["allow_v"]
            totals[g+"/distinct"]+=row["v_last"]!=""
            totals[g+"/changed"]+=bool(row["allow_v"] and row["v_last"]!="")
        totals["paid"] += len(ROLES)*row["budget"]
        for q,threshold in c.LEVELS:
            hits = {r:int(v<=threshold) for r,v in gaps.items()}
            for g in groups:
                head = g+"/"+q+"/"
                for r,hit in hits.items():
                    totals[head+"hits/"+r]+=hit
                    if r=="gate": continue
                    delta = hits["gate"]-hit
                    deltas[head+r]+=delta
                    totals[head+"saved/"+r]+=delta>0
                    totals[head+"lost/"+r]+=delta<0
                deltas[head+"retention"]+=100*(hits["gate"]-hits["parent"])-99*(hits["v"]-hits["parent"])
    for k,v in deltas.items():
        totals[k+"/sq"]+=v*v
        totals[k+"/nz"]+=v!=0


def block_hash(domain,policy,block):
    return hashlib.sha256(b"spiral-opt/flank-gate/block/v1\0"+F.canonical([domain,policy,block])+b"\0")


def measure(folder,start,blocks,domain,policy):
    counts = Counter()
    cells = c.expected_cells(domain)
    with c.compressed(folder/"cases.csv.gz") as stream:
        writer = csv.DictWriter(stream,(*BASE,*active(policy),*OUTCOMES),lineterminator="\n")
        if start==0: writer.writeheader()
        for block in blocks:
            ledger = block_hash(domain,policy,block)
            rows = []
            for j,cell in enumerate(cells):
                row,gaps,example = case(block,cell,policy,ledger,witness=block["id"]==0 and j==0)
                rows.append((row,gaps))
                if example:
                    with c.compressed(folder/"example.json.gz") as out:
                        out.write(F.canonical(example).decode())
            rows[-1][0]["block_sha256"]=ledger.hexdigest()
            writer.writerows(row for row,_ in rows)
            accumulate(rows,counts)
    return counts


def estimate(net,sq,n,denom):
    gain = net/(n*denom)
    se = math.sqrt((n*sq-net*net)/(n*n*(n-1)))/denom
    return dict(gain=gain,ci99=[gain-Z*se,gain+Z*se])


def statistics(totals,domain,n):
    grid = c.expected_cells(domain)
    sizes = Counter(f for f,_,_ in grid)
    sizes.update(str(b) for _,_,b in grid)
    sizes["all"] = len(grid)
    result = {}
    for g,m in sizes.items():
        group = {k:totals[g+"/"+k] for k in ("cases","allow_v","distinct","changed")}
        c.require(group["cases"]==n*m, "incomplete matched cases")
        for q,_ in c.LEVELS:
            head=g+"/"+q+"/"
            hits={r:totals[head+"hits/"+r] for r in ROLES}
            pairs={}
            for r in REFS:
                net=hits["gate"]-hits[r]
                saved,lost=(totals[head+k+"/"+r] for k in ("saved","lost"))
                c.require(net==saved-lost,"paired count mismatch")
                pairs[r]=dict(net=net,saved=saved,lost=lost,nonzero_blocks=totals[head+r+"/nz"],
                              **estimate(net,totals[head+r+"/sq"],n,m))
            retention=100*pairs["parent"]["net"]-99*(hits["v"]-hits["parent"])
            group[q]=dict(hits=hits,paired=pairs,retention=dict(hundredths=retention,
                          **estimate(retention,totals[head+"retention/sq"],n,100*m)))
        result[g]=group
    return result


def checks(groups,domain):
    if domain=="affine":
        return dict(cusp_strict_vs_parent=groups["cusp"]["strict"]["paired"]["parent"]["ci99"][0]>0,
                    cusp_strict_vs_t4=groups["cusp"]["strict"]["paired"]["t4"]["ci99"][0]>0,
                    cusp_strict_99pct_v=groups["cusp"]["strict"]["retention"]["ci99"][0]>=0,
                    affine_strict_vs_t4=groups["all"]["strict"]["paired"]["t4"]["ci99"][0]>0,
                    affine_coarse_vs_v=groups["all"]["coarse"]["paired"]["v"]["ci99"][0]>-.0001)
    return dict(familiar_strict_vs_v=groups["all"]["strict"]["paired"]["v"]["ci99"][0]>0,
                familiar_strict_vs_parent=groups["all"]["strict"]["paired"]["parent"]["ci99"][0]>=0,
                familiar_coarse_vs_parent=groups["all"]["coarse"]["paired"]["parent"]["ci99"][0]>-.0001)


def run(stage,out,workers,selection):
    policy=load_lock(selection)
    split,domain,n,seed=SPEC[stage]
    config=dict(stage=stage,domain=domain,split=split,blocks=n,seed=seed,winner=policy,selection_sha256=c.sha(selection),
                sources=c.source_hashes(SOURCES))
    with c.stage(out,config) as identity:
        blocks=c.history.draw(split,n,seed)
        manifest=out/"blocks.json.gz"
        if manifest.exists():
            c.require(c.read_json_gz(manifest)=={domain:blocks},"resumed parameters differ")
        else:
            tmp=out/"blocks.pending.gz"
            tmp.unlink(missing_ok=True)
            with c.compressed(tmp) as s: s.write(F.canonical({domain:blocks}).decode())
            tmp.replace(manifest)
        parts=c.run_shards(measure,out,identity,blocks,(domain,policy),workers)
        total=Counter()
        for record in parts: total.update(record["counts"])
        groups=statistics(total,domain,n)
        criteria=checks(groups,domain)
        c.require(total["paid"]==n*16*384*len(ROLES),"wrong physical budget")
        raw=c.concatenate(out,parts,"cases.csv.gz")
        shutil.copyfile(out/"parts/0000000/example.json.gz",out/"example.json.gz")
        summary=dict(**config,matched_cases=n*16,physical_runs=n*16*len(ROLES),paid_objective_calls=total["paid"],
                     groups=groups,checks=criteria,passed=all(criteria.values()),raw_sha256=raw,blocks_sha256=c.sha(manifest),
                     example_sha256=c.sha(out/"example.json.gz"),workers=workers,shards=len(parts),
                     python=platform.python_version(),platform=platform.platform())
        c.write_json(out/"summary.json",summary)
        print(stage,n*16,"complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=SPEC); p.add_argument("output",type=Path); p.add_argument("--workers",type=int,default=5)
    p.add_argument("--selection",type=Path,default=RESULTS/"selection/selection.json")
    args=p.parse_args(); run(args.stage,args.output,args.workers,args.selection)
