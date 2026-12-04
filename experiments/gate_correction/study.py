"""Measure the frozen switch correction in bounded, resumable batches of whole blocks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import sys
import tempfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.gate_correction import fit,solver
from experiments.gate_sweep import study as prior


SPEC={"confirm":("familiar",327680,202612050101),"transfer":("affine",65536,202612050102)}
ROLES=("legacy","parent","t2","t4","previous","candidate")
REFS=ROLES[:-1]
LEVELS=(("primary",.01),("strict",.001))
LOCK="d33ef86bae11b4331d68af2ff8acac7dd693e06265cbe84d5e57e35c48809ce0"
SELECTION=Path(__file__).with_name("results")/"development"/"selection.json"
SOURCES=(*fit.SOURCES,"experiments/gate_correction/__init__.py","experiments/gate_correction/study.py")
CHUNK=512
Z=2.5758293035489004
need=prior.require


def active_features(rule):
    groups=(*solver.previous.clauses_for(solver.PREVIOUS),*solver.parse(rule))
    return sorted({key for group in groups if group for key,_,_ in group})


def fields(rule):
    return ("block","family","width","budget","previous_cutoff","candidate_cutoff",*active_features(rule),
            *(f"{r}_{k}" for r in prior.FIXED for k in ("x","fun")),*(f"{r}_gap" for r in ROLES),"block_sha256")


def draw(stage,n,seed):
    cases=prior.common.cases
    with patch.dict(cases.SIZES,{stage:n}),patch.dict(cases.SPLIT_SEEDS,{stage:seed}):
        return cases.make_blocks(stage)


def invoke(role,rule,obj,bounds,budget,minimum,scale,capture):
    if role in prior.FIXED:
        return prior.measure(role,prior.FIXED[role],obj,bounds,budget,minimum,scale,capture)
    engine=solver.previous if role=="previous" else solver
    arm=solver.PREVIOUS if role=="previous" else rule
    with patch.object(prior,"solver",engine):
        return prior.measure("winner",arm,obj,bounds,budget,minimum,scale,capture)


def block_hasher(domain,block,rule):
    identity=prior.canonical([domain,block,rule]).encode()
    return hashlib.sha256(b"spiral-opt/gate-correction/block/v1\0"+identity+b"\0")


def measure_block(domain,block,rule):
    ledger=block_hasher(domain,block,rule)
    rows=[]
    example=None
    keys=active_features(rule)
    for j,(family,width,budget) in enumerate(prior.terminal.cells_for(domain)):
        f,bounds,minimum,scale=prior.common.cases.make_case(block,family,width)
        capture=block["id"]==0 and j==0
        result,paid,stats={},{},{}
        for role in ROLES:
            stats[role],paid[role],result[role]=invoke(role,rule,f,bounds,budget,minimum,scale,capture)
        scout=paid["parent"][:16*(budget-48)]
        prefix=paid["parent"][:-64]
        need(all(x.startswith(scout) for x in paid.values()) and
             all(paid[r].startswith(prefix) for r in ROLES if r!="legacy") and
             paid["t2"][:-32]==paid["parent"][:-32],"inconsistent paid prefixes")
        vals=solver.features(list(prior.common.PAIR.iter_unpack(prefix)),bounds)
        old=solver.previous.choose_cutoff(solver.PREVIOUS,vals)
        new=solver.choose_cutoff(rule,vals)
        prefix_hash=hashlib.sha256(prefix).hexdigest()
        for role,arm,engine,k,names in (("previous",solver.PREVIOUS,solver.previous,old,solver.original.FEATURE_NAMES),
                                       ("candidate",rule,solver.kernel(rule),new,solver.FEATURE_NAMES)):
            res=result[role]
            decision=engine.decision_digest(arm,prefix_hash,vals,k)
            branch=stats["t"+str(k)]["trace_sha256"]
            need(paid[role]==paid["t"+str(k)] and res["chosen_cutoff"]==k and res["gate_prefix_sha256"]==prefix_hash
                 and res["features"]=={x:vals[x] for x in names} and res["decision_sha256"]==decision
                 and res["branch_trace_sha256"]==branch and res["trace_sha256"]==engine.trace_digest(decision,branch),
                 "gate differs from independently measured choice")
        row=dict(block=block["id"],family=family,width=width,budget=budget,previous_cutoff=old,candidate_cutoff=new,
                 block_sha256="",**{k:vals[k] for k in keys})
        ledger.update(struct.pack(">IdIBB",j,width,budget,old,new))
        ledger.update(bytes.fromhex(prefix_hash))
        for role in ROLES:
            measured=stats[role]
            row[f"{role}_gap"]=measured["gap"]
            if role in prior.FIXED:
                for k in ("x","fun"):
                    row[f"{role}_{k}"]=measured[k]
            ledger.update(struct.pack(">dddI",*(measured[k] for k in ("x","fun","gap","physical"))))
            ledger.update(bytes.fromhex(measured["eval_sha256"]))
            ledger.update(bytes.fromhex(measured["trace_sha256"]) if measured["trace_sha256"] else bytes(32))
        rows.append(row)
        if capture:
            example=dict(domain=domain,block=block["id"],family=family,width=width,budget=budget,
                         features=vals,previous_cutoff=old,candidate_cutoff=new,arms={})
            for role in ROLES:
                example["arms"][role]=dict(observations=list(prior.common.PAIR.iter_unpack(paid[role])),
                                           decisions=result[role].get("trace"),**stats[role])
    rows[-1]["block_sha256"]=ledger.hexdigest()
    return rows,example


def accumulate(acc,rows):
    sums=Counter()
    for row in rows:
        family=row["family"]
        oc,nc=row["previous_cutoff"],row["candidate_cutoff"]
        route=f"{oc}to{nc}"
        acc["cases"]+=1
        acc["paid"]+=row["budget"]*len(ROLES)
        for k,cut in LEVELS:
            hits={r:int(row[r+"_gap"]<=cut) for r in ROLES}
            for r,h in hits.items():
                acc[f"{k}/{r}"]+=h
                if r!="candidate":
                    sums[f"{k}/{r}"]+=hits["candidate"]-h
            if k=="strict":
                delta=hits["candidate"]-hits["previous"]
                for label in ("all",family,route):
                    acc[f"routes/{label}/cases"]+=1
                    acc[f"routes/{label}/rescues"]+=delta>0
                    acc[f"routes/{label}/losses"]+=delta<0
                    acc[f"routes/{label}/changed"]+=oc!=nc
    for pair,d in sums.items():
        acc["d/"+pair]+=d
        acc["sq/"+pair]+=d*d
        acc["nz/"+pair]+=d!=0


def report(acc,n):
    cases=acc["cases"]
    need(cases==16*n and n>1 and acc["paid"]==cases*384*len(ROLES),"incomplete accounting")
    paired={r:{} for r in REFS}
    for r in REFS:
        for level,_ in LEVELS:
            pair=f"{level}/{r}"
            d=acc["d/"+pair]
            mean=d/cases
            se=math.sqrt((n*acc["sq/"+pair]-d*d)/(n*n*(n-1)))/16
            paired[r][level]=dict(net_hits=d,gain=mean,ci99=[mean-Z*se,mean+Z*se],nonzero_blocks=acc["nz/"+pair])
    checks=dict(strict_vs_previous=paired["previous"]["strict"]["ci99"][0]>0,
                strict_vs_t2=paired["t2"]["strict"]["ci99"][0]>0,
                coarse_vs_previous=paired["previous"]["primary"]["ci99"][0]>-.0001,
                coarse_vs_t2=paired["t2"]["primary"]["ci99"][0]>-.0005,
                coarse_vs_legacy=paired["legacy"]["primary"]["ci99"][0]>0,
                coarse_vs_parent=paired["parent"]["primary"]["gain"]>=0)
    routes={}
    for key,value in acc.items():
        if key.startswith("routes/"):
            _,group,metric=key.split("/")
            routes.setdefault(group,{})[metric]=value
    return dict(matched_cases=cases,physical_runs=cases*len(ROLES),paid_objective_calls=acc["paid"],
                hits={r:{k:acc[f"{k}/{r}"] for k,_ in LEVELS} for r in ROLES},paired=paired,
                routing=routes,checks=checks,passed=all(checks.values()))


def make_part(job):
    directory,identity,domain,start,blocks,rule=job
    parts=directory/"parts"
    name=parts/f"{start:07d}"
    if name.exists():
        meta=json.loads((name/"part.json").read_text())
        need(meta["identity"]==identity and meta["first"]==start and meta["blocks"]==len(blocks)
             and meta["sha256"]==fit.sha(name/"rows.csv.gz"),"checkpoint integrity mismatch")
        return meta
    with tempfile.TemporaryDirectory(dir=parts) as temp:
        part=Path(temp)/"part"
        part.mkdir()
        path=part/"rows.csv.gz"
        acc=Counter()
        with prior.common.compressed(path) as stream:
            writer=csv.DictWriter(stream,fields(rule),lineterminator="\n")
            if start==0:
                writer.writeheader()
            for block in blocks:
                rows,example=measure_block(domain,block,rule)
                writer.writerows(rows)
                accumulate(acc,rows)
                if example:
                    with prior.common.compressed(part/"example.json.gz") as f:
                        f.write(prior.canonical(example))
        meta=dict(identity=identity,first=start,blocks=len(blocks),sha256=fit.sha(path),counts=acc)
        (part/"part.json").write_text(prior.canonical(meta))
        os.rename(part,name)
    return meta


def atomic_json(path,data):
    temp=path.with_suffix(".pending")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    os.replace(temp,path)


def run(stage,out,workers,selection,digest):
    need(workers>=1 and digest==LOCK,"invalid worker count or lock")
    rule=fit.load_lock(selection,digest)
    domain,n,seed=SPEC[stage]
    source={p:fit.sha(ROOT/p) for p in SOURCES}
    config=dict(stage=stage,domain=domain,blocks=n,seed=seed,selection_sha256=digest,source_sha256=source)
    identity=hashlib.sha256(prior.canonical(config).encode()).hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    with (out/".run.lock").open("a+") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(not (out/"summary.json").exists(),"stage already complete")
        marker=out/"config.json"
        if marker.exists():
            need(json.loads(marker.read_text())==config,"existing stage uses a different protocol")
        else:
            need(not (out/"parts").exists(),"existing checkpoints have no config")
            atomic_json(marker,config)
        (out/"parts").mkdir(exist_ok=True)
        blocks=draw(stage,n,seed)
        manifest=out/"blocks.json.gz"
        with tempfile.TemporaryDirectory(dir=out) as temp:
            tmp=Path(temp)/"blocks.json.gz"
            with prior.common.compressed(tmp) as f:
                f.write(prior.canonical({domain:blocks}))
            if manifest.exists():
                need(fit.sha(manifest)==fit.sha(tmp),"regenerated parameters differ")
            else:
                os.rename(tmp,manifest)
        starts=list(range(0,n,CHUNK))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(make_part,(out,identity,domain,i,blocks[i:i+CHUNK],rule)) for i in starts]
            parts={}
            for index,job in enumerate(as_completed(jobs),1):
                item=job.result()
                parts[item["first"]]=item
                if index % max(1,len(jobs)//16)==0:
                    print(f"{stage} {index}/{len(jobs)} checkpoints",flush=True)
        acc=Counter()
        raw=out/"cases.csv.gz"
        with (out/"cases.pending").open("wb") as f:
            for i in starts:
                meta=parts[i]
                acc.update(meta["counts"])
                with (out/"parts"/f"{i:07d}"/"rows.csv.gz").open("rb") as part:
                    shutil.copyfileobj(part,f)
        os.replace(out/"cases.pending",raw)
        ex=out/"example.json.gz"
        shutil.copyfile(out/"parts"/"0000000"/"example.json.gz",ex)
        result=dict(**config,winner=rule,completed_parts=len(parts),errors=0,raw_sha256=fit.sha(raw),
                    blocks_sha256=fit.sha(manifest),example_sha256=fit.sha(ex),workers=workers,
                    python=platform.python_version(),platform=platform.platform(),**report(acc,n))
        atomic_json(out/"summary.json",result)
        print(f"{stage} complete: {acc['cases']} cases, {acc['paid']} paid evaluations",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=SPEC)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--selection",type=Path,default=SELECTION)
    p.add_argument("--selection-sha256",default=LOCK)
    a=p.parse_args()
    run(a.stage,a.output,a.workers,a.selection,a.selection_sha256)
