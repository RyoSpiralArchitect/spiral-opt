"""Recompute the development ranking, audit every fresh pair, and replay complete sampled blocks."""
import argparse
from array import array
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments import affine_finish, gate_correction
from experiments.affine_finish import common as c, develop, solver, study
from experiments.gate_correction import verify as prior_check
from experiments.gate_sweep import verify as fixed_check

ROLES = ("legacy","t2","t4","parent","candidate")
REFS = ("legacy","t2","t4","parent","oracle")
LEVELS = {"coarse":.01,"strict":.001}
Z = 2.5758293035489004
SPEC = {"affine-a":("transfer","affine",98304,202612050301), "affine-b":("transfer","affine",98304,202612050302),
        "familiar":("confirm","familiar",32768,202612050303)}
need = c.require


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def historical():
    seen = prior_check.historical_centers()
    for stage,(domain,n,seed) in prior_check.SPEC.items():
        folder = ROOT/"experiments/gate_correction/results"/stage
        prior_check.reconcile_blocks(folder/"blocks.json.gz",stage,domain,n,seed,seen)
    need(len(seen)==591808,"historical centers differ")
    return seen


def training(folder):
    selected = json.loads((folder/"selection.json").read_text())
    summary = json.loads((folder/"summary.json").read_text())
    winner = study.load_lock(folder/"selection.json")
    need(selected["training_summary_sha256"]==c.sha(folder/"summary.json") and selected["ranking_sha256"]==c.sha(folder/"ranking.csv.gz")
         and all(c.sha(folder/k)==v for k,v in summary["files"].items()),"training receipt differs")
    data = []
    with gzip.open(folder/"differences.csv.gz","rt",newline="") as stream:
        for r in csv.DictReader(stream):
            data.append(dict(f=develop.FAMILIES.index(r["family"]),fold=int(r["block"])%4, block=int(r["block"]),
                             one=float(r["one"]),both=float(r["both"]),width=float(r["radius"]),pc=int(r["parent_coarse"]),
                             ps=int(r["parent_strict"]), cm=int(r["coarse_mask"]),sm=int(r["strict_mask"])))
    expect=Counter(r["block"] for r in data)
    charges=Counter()
    with gzip.open(folder/"development-blocks.csv.gz","rt",newline="") as stream:
        n=0
        for row in csv.DictReader(stream):
            need(int(row["block"])==n and int(row["parent_paid"])==6144 and
                 int(row["discordant_cases"])==expect[n] and fixed_check.old.check_digest(row["sha256"]),"bad calibration block")
            charges.update({k:int(row[k]) for k in ("parent_paid","new_probe_calls","discordant_cases")})
            n+=1
    need(n==65536 and all(charges[k]==summary[k] for k in charges) and summary["cases"]==16*n,"bad development sizes")
    rank=[]
    for name, cfg in solver.RULES.items():
        picked=[] if cfg.action<0 else [r for r in data if (cfg.radius is None or r["width"]<=cfg.radius) and
                                       (cfg.flanks=="none" or r[cfg.flanks]>=cfg.threshold)]
        coarse=[0]*4; strict=[0]*4
        for r in picked:
            coarse[r["f"]]+=((r["cm"]>>cfg.action)&1)-r["pc"]
            strict[r["fold"]]+=((r["sm"]>>cfg.action)&1)-r["ps"]
        criteria=(max(0,*(-v for v in coarse)),-min(strict),-sum(strict),-sum(coarse),
                  sum((cfg.flanks!="none",cfg.radius is not None)),name)
        rank.append((criteria,coarse,strict))
    rank.sort()
    with gzip.open(folder/"ranking.csv.gz","rt",newline="") as source:
        rows=csv.reader(source); next(rows)
        for i,(key,coarse,strict) in enumerate(rank,1):
            need(next(rows)==list(map(str,[i,key[-1],key[0],*coarse,*strict])),"wrong development rank")
        need(next(rows,None) is None,"extra ranked branch")
    need(rank[0][0][-1]==winner and len(rank)==selected["candidates"]==676,"wrong selection")
    # Recompute the paid calibration history at regularly spaced archived centers.
    blocks=c.read_json_gz(develop.HIST/"blocks.json.gz")["affine"]
    sample={(len(blocks)-1)*i//16 for i in range(17)}
    with gzip.open(folder/"development-blocks.csv.gz","rt",newline="") as stream:
        for record in csv.DictReader(stream):
            i=int(record["block"])
            if i not in sample: continue
            ledger=hashlib.sha256(b"spiral-opt/affine-finish/calibration/v1\0"+canonical(blocks[i])+b"\0")
            extra=0
            for family,width,budget in fixed_check.expected_cells("affine"):
                fun,bounds,_,_=fixed_check.cases.make_case(blocks[i],family,width)
                events=[]
                def pay(x):
                    y=fun(x); events.append((x,y)); return y
                parent=gate_correction.run_locked(pay,bounds,budget)
                need(len(events)==budget,"development replay cost")
                raw=b"".join(struct.pack(">dd",*e) for e in events)
                points=dict(events[:-1]); native=events[-1][0]
                shape=solver.valley(points,bounds,budget)
                coords=solver.coordinates(shape,points,native)
                ledger.update(hashlib.sha256(raw).digest()); ledger.update(bytes.fromhex(parent["trace_sha256"]))
                ledger.update(canonical(None if shape is None else solver.asdict(shape))+b"\0")
                values={native:events[-1][1]}
                for x in coords:
                    if x not in values: values[x]=fun(x)
                    ledger.update(struct.pack(">dd",x,values[x]))
                extra+=len(values)-1
            need(ledger.hexdigest()==record["sha256"] and extra==int(record["new_probe_calls"]),"development replay differs")
    return dict(winner=winner,verified_ranks=len(rank),discordant_cases=len(data),development_cases=summary["cases"],
                parent_calls=charges["parent_paid"],additional_probe_calls=charges["new_probe_calls"],
                replayed_training_blocks=sorted(sample),training_summary_sha256=c.sha(folder/"summary.json"))


def check_selected(row, fun, bounds):
    native,picked=(float(row[k]) for k in ("native","picked"))
    need(all(math.isfinite(x) and bounds[0]<=x<=bounds[1] for x in (native,picked)),"invalid native or chosen point")
    if row["bottom"]=="":
        need(all(row[k]=="" for k in study.SHAPE) and native==picked,"invalid empty valley")
        return
    l,b,r=(float(row[k]) for k in ("left","bottom","right"))
    yl,yb,yr=(fun(x) for x in (l,b,r))
    need(bounds[0]<=l<b<r<=bounds[1] and yb<min(yl,yr),"stored bracket fails its strict minimum test")
    # Independent geometric derivation with local height scaling. In exact arithmetic
    # the V is the intersection with the reflection of the steeper secant.
    big=max(yl-yb,yr-yb)
    p=((yl-yb)/big)*((r-b)/(r-l)); q=((yr-yb)/big)*((b-l)/(r-l))
    if max(p,q)==0:
        expected=b
    elif p>=q:
        expected=b+((r-b)*.5)*(1-q/p)
    else:
        expected=b-((b-l)*.5)*(1-p/q)
    recorded=None if row["symmetric"]=="" else float(row["symmetric"])
    tol=32*max(math.ulp(l),math.ulp(r),math.ulp(r-l))
    need(recorded is not None and abs(expected-recorded)<=tol,"V fit disagrees with independent local geometry")
    chosen=recorded if l<recorded<r and recorded!=b else native
    need(picked==chosen,"rule picked a different action")


def replay(rows,cells,domain,block,witness):
    ledger=hashlib.sha256(b"spiral-opt/affine-finish/block/v1\0"+canonical([domain,block,affine_finish.LOCKED_RULE])+b"\0")
    for j,(row,(family,width,budget)) in enumerate(zip(rows,cells,strict=True)):
        f,bounds,minimum,scale=fixed_check.cases.make_case(block,family,width)
        results={}; histories={}; cutoff=int(row["cutoff"])
        native,picked=(float(row[k]) for k in ("native","picked"))
        ledger.update(canonical([family,width,budget,cutoff,native,picked])+b"\0")
        for role in ROLES:
            paid=[]
            def charge(x):
                y=f(x); paid.append((x,y)); return y
            if role=="legacy": result=fixed_check.run_schedule(fixed_check.ROLES[role],charge,bounds,budget)
            elif role in ("t2","t4"): result=fixed_check.fixed.run_rule(fixed_check.ROLES[role],charge,bounds,budget,capture=True)
            elif role=="parent": result=gate_correction.run_locked(charge,bounds,budget,capture=True)
            else: result=affine_finish.run_locked(charge,bounds,budget,capture=True)
            raw=b"".join(struct.pack(">dd",*e) for e in paid)
            x,y=min(paid,key=lambda t:t[1]); gap=max(0.,(y-minimum)/scale)
            need(len(paid)==budget==result["logical"]==result["physical"] and result["cache_hits"]==0 and
                 (x,y)==(result["x"],result["fun"]) and float(row[role+"_x"])==x and float(row[role+"_gap"])==gap,"solver replay mismatch")
            digest=hashlib.sha256(raw).digest()
            if role!="legacy": need(digest.hex()==result["evaluations_sha256"],"wrong paid hash")
            if role=="candidate":
                decision=result["decision"]
                h=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+canonical(decision)).digest()
                need(result["observations"]==paid and decision["prefix_sha256"]==hashlib.sha256(raw[:-16]).hexdigest() and
                     decision["native"]==native and decision["picked"]==picked and decision["parent_decision_sha256"]==
                     results["parent"]["decision_sha256"] and h.hex()==result["decision_sha256"] and
                     result["trace_sha256"]==hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+digest+h).hexdigest(),"decision replay")
                shape=decision["valley"]
                for k in study.SHAPE:
                    a=None if shape is None else shape[k]; value=None if row[k]=="" else float(row[k])
                    need(a==value,"valley measurement differs")
                if witness and j==0: need(json.loads(json.dumps(decision))==witness["decision"],"example decision differs")
            ledger.update(struct.pack(">dddI",x,y,gap,len(paid))); ledger.update(digest)
            ledger.update(bytes(32) if role=="legacy" else bytes.fromhex(result["trace_sha256"]))
            histories[role]=raw; results[role]=result
            if witness and j==0:
                ex=witness["arms"][role]
                need(ex==dict(observations=[list(t) for t in paid],trace=json.loads(json.dumps(result.get("trace"))),
                              x=x,fun=y,gap=gap,physical=budget,trace_sha256=result.get("trace_sha256"),
                              evaluations_sha256=digest.hex()),"example paid history differs")
        need(histories["candidate"][:-16]==histories["parent"][:-16] and histories["parent"]==histories["t"+str(cutoff)]
             and all(v.startswith(histories["parent"][:16*(budget-48)]) for v in histories.values()),"prefix or fixed branch differs")
    need(ledger.hexdigest()==rows[-1]["block_sha256"],"block trajectory commitment differs")


def verify_panel(root,stage,seen,replay_all):
    d=root/stage; s=json.loads((d/"summary.json").read_text())
    split,domain,n,seed=SPEC[stage]
    need((s["split"],s["domain"],s["blocks"],s["seed"],s["stage"],s["winner"])==(split,domain,n,seed,stage,affine_finish.LOCKED_RULE)
         and s["sources"]==c.source_hashes(study.SOURCES) and s["selection_sha256"]==affine_finish.SELECTION_SHA256,"wrong experiment")
    for path,key in (("cases.csv.gz","raw_sha256"),("blocks.json.gz","blocks_sha256"),("example.json.gz","example_sha256")):
        need(c.sha(d/path)==s[key],"archive differs")
    blocks=prior_check.reconcile_blocks(d/"blocks.json.gz",split,domain,n,seed,seen)
    cells=fixed_check.expected_cells(domain); ex=c.read_json_gz(d/"example.json.gz")
    need((ex["block"],ex["family"],ex["width"],ex["budget"])==(0,*cells[0]) and set(ex["arms"])==set(ROLES),"wrong example")
    sizes=Counter(f for f,_,_ in cells); sizes.update(str(b) for _,_,b in cells); sizes["all"]=16
    vec={(g,k,r):array("b") for g in sizes for k in LEVELS for r in REFS}
    hits=Counter(); change=Counter(); saved=Counter(); lost=Counter()
    regular={(n-1)*i//16 for i in range(17)}
    witnessed=set(); replayed=[]; paid=0
    with gzip.open(d/"cases.csv.gz","rt",newline="") as stream:
        records=csv.DictReader(stream)
        need(tuple(records.fieldnames)==study.FIELDS,"wrong schema")
        for i,block in enumerate(blocks):
            rows=[]; deltas=Counter(); sample=replay_all or i in regular
            for j,(family,width,budget) in enumerate(cells):
                row=next(records); rows.append(row)
                need((int(row["block"]),row["family"],float(row["width"]),int(row["budget"]))==(i,family,width,budget) and
                     (fixed_check.old.check_digest(row["block_sha256"]) if j==15 else row["block_sha256"]==""),"incomplete case sequence")
                f,bounds,minimum,scale=fixed_check.cases.make_case(block,family,width); check_selected(row,f,bounds)
                native,picked,px=(float(row[k]) for k in ("native","picked","prefix_best_x"))
                py=f(px); gaps={}
                need(bounds[0]<=px<=bounds[1] and row["cutoff"] in ("2","4"),"invalid prefix or cutoff")
                for r in ROLES:
                    x=float(row[r+"_x"]); y=f(x); g=float(row[r+"_gap"])
                    need(bounds[0]<=x<=bounds[1] and math.isfinite(y) and (y-minimum)/scale>=-1e-11 and
                         g==max(0.,(y-minimum)/scale),"stored best or normalized gap differs")
                    if r in ("parent","candidate"):
                        last=native if r=="parent" else picked
                        need(x==(last if f(last)<py else px),"returned point inconsistent with last request")
                    gaps[r]=g
                fixed="t"+row["cutoff"]
                need(all(row["parent_"+k]==row[fixed+"_"+k] for k in ("x","gap")),"parent differs from selected fixed finish")
                groups=("all",family,str(budget)); paid+=budget*len(ROLES)
                for g in groups: change[g]+=native!=picked
                for k,threshold in LEVELS.items():
                    h={r:int(gaps[r]<=threshold) for r in ROLES}; h["oracle"]=max(h["t2"],h["t4"])
                    for r,hv in h.items():
                        for g in groups: hits[g,k,r]+=hv
                        if r=="candidate": continue
                        v=h["candidate"]-hv
                        for g in groups:
                            key=g,k,r; deltas[key]+=v; saved[key]+=v>0; lost[key]+=v<0
                    if k=="strict":
                        group=(family,native!=picked,h["candidate"]-h["parent"],h["candidate"]-h["oracle"])
                        if group not in witnessed: sample=True; witnessed.add(group)
            for key,values in vec.items(): values.append(deltas[key])
            if sample:
                replay(rows,cells,domain,block,ex if i==0 else None); replayed.append(i)
        need(next(records,None) is None,"unexpected extra case")
    for g,m in sizes.items():
        group=s["groups"][g]; need(group["cases"]==n*m and group["replacements"]==change[g],"routing totals differ")
        for k in LEVELS:
            need(group[k]["hits"]=={r:hits[g,k,r] for r in (*ROLES,"oracle")},"hit totals differ")
            for r in REFS:
                key=g,k,r; arr=vec[key]; a=group[k]["paired"][r]
                mean=statistics.mean(arr)/m; err=Z*statistics.stdev(arr)/(m*math.sqrt(n))
                need((sum(arr),sum(v!=0 for v in arr),saved[key],lost[key])==(a["net"],a["nonzero_blocks"],a["saved"],a["lost"])
                     and max(abs(x-y) for x,y in zip((mean,mean-err,mean+err),(a["gain"],*a["ci99"])))<1e-14,"paired inference differs")
    overall=s["groups"]["all"]
    def lo(k,r): return overall[k]["paired"][r]["ci99"][0]
    if domain=="affine":
        checks={f"strict_vs_{r}":lo("strict",r)>0 for r in ("parent","t2","t4")}
        checks.update({f"coarse_vs_{r}":lo("coarse",r)>-.0001 for r in ("parent","t4")})
        checks["coarse_vs_legacy"]=lo("coarse","legacy")>0
    else: checks={f"{k}_retention_vs_parent":lo(k,"parent")>-.0005 for k in LEVELS}
    need(checks==s["checks"] and all(checks.values())==s["passed"] and paid==s["paid_objective_calls"] and
         s["matched_cases"]==n*16 and s["physical_runs"]==n*16*len(ROLES),"wrong costs, criteria or verdict")
    return dict(stage=stage, matched_cases=n*16, physical_runs=n*16*len(ROLES), paid_objective_calls=paid, checks=checks,
                passed=all(checks.values()), replayed_blocks=replayed, replayed_runs=len(replayed)*16*len(ROLES),
                raw_sha256=s["raw_sha256"], summary_sha256=c.sha(d/"summary.json"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path); p.add_argument("--write",type=Path); p.add_argument("--replay-all",action="store_true")
    args=p.parse_args()
    dev=training(c.RESULTS/"development")
    seen=historical(); old=len(seen)
    panels=[verify_panel(args.results,stage,seen,args.replay_all) for stage in SPEC]
    result=dict(development=dev, panels=panels, historic_centers=old, new_centers=len(seen)-old, all_centers=len(seen),
                replay_all=args.replay_all, verifier_sha256=c.sha(Path(__file__)), selection_sha256=affine_finish.SELECTION_SHA256)
    if args.write: c.write_json(args.write,result)
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
