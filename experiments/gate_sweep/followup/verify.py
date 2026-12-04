"""Re-score the two fresh panels and verify independent samples of paid trajectories on Linux."""
import argparse
from collections import Counter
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.gate_sweep import verify as past
from experiments.gate_sweep.followup import fit, policy, study


LOCK = "99d2c852d43fb8e24d4daf9017be06028ce5c1807abb6a09cd680329fabdf4e1"
SPEC = {"confirm":("familiar",65536,202612049201), "transfer":("affine",32768,202612049202)}
ROLES = ("legacy","parent","t2","t4","winner")
TARGETS = {"primary":.01, "strict":.001}
Z = 2.5758293035489004
need = past.require


def predicate(group, values):
    return all(past.OPS[op](values[key], threshold) for key,op,threshold in group)


def review_selection(folder, first_cases):
    selection = folder/"selection.json"
    winner = fit.load_lock(selection, LOCK)
    s = json.loads(selection.read_text())
    path = folder/"differences.csv.gz"
    need(fit.sha(path)==s["differences_sha256"],"development difference hash mismatch")
    with gzip.open(path,"rt",newline="") as f:
        rows = list(csv.DictReader(f))
    need(len(rows)==s["differing_rows"],"incorrect differing row count")
    if first_cases:
        ordered = iter(rows)
        for stage in ("screen","confirm","transfer"):
            raw = first_cases/stage/"cases.csv.gz"
            need(fit.sha(raw)==s["previous_raw_sha256"][stage],"wrong first-study raw file")
            with gzip.open(raw,"rt",newline="") as f:
                for r in csv.DictReader(f):
                    g2,g4 = float(r["t2_gap"]),float(r["t4_gap"])
                    deltas = [(g4<=q)-(g2<=q) for q in TARGETS.values()]
                    if any(deltas):
                        entry = next(ordered)
                        need(entry["stage"]==stage and all(entry[k]==r[k] for k in
                             ("domain","block","family","width","budget","features")) and
                             [int(entry["coarse"]),int(entry["strict"])]==deltas,"different development case")
        need(next(ordered,None) is None,"extra differences in development table")

    # Use sets of row indices and direct sums. The trainer uses integer masks.
    values = [json.loads(row["features"]) for row in rows]
    chosen = {name:{i for i,v in enumerate(values) if predicate(group,v)} for name,group in policy.REGIONS.items()}
    lookup = [(0 if r["domain"]=="familiar" else 1,int(r["block"])%4,int(r["coarse"]),int(r["strict"])) for r in rows]
    candidates = []
    for names in policy.candidates():
        selected = set.union(*(chosen[name] for name in names))
        coarse, folds = [0,0], [0]*8
        for i in selected:
            d,k,c,t = lookup[i]
            coarse[d] += c
            folds[d*4+k] += t
        weighted = [v*(5 if i<4 else 9) for i,v in enumerate(folds)]
        totals = [sum(weighted[:4]),sum(weighted[4:])]
        length = sum(len(policy.REGIONS[name]) for name in names)
        key = (min(coarse)<0,-min(weighted),-min(totals),-sum(totals),length,"__or__".join(names))
        candidates.append((key,coarse,folds))
    candidates.sort()
    ranking = folder/"ranking.csv.gz"
    need(fit.sha(ranking)==s["ranking_sha256"] and len(candidates)==s["policies"],"incorrect ranking archive")
    with gzip.open(ranking,"rt",newline="") as f:
        table = csv.reader(f)
        next(table)
        for i,(key,coarse,folds) in enumerate(candidates,1):
            need(next(table)==list(map(str,(i,key[-1],int(not key[0]),key[-2],*coarse,*folds))),"ranking mismatch")
        need(next(table,None) is None,"extra ranked candidate")
    need(candidates[0][0][-1]==winner and sum(not k[0] for k,_,_ in candidates)==s["coarse_eligible"],
         "wrong winner or eligible count")
    return s


def prepare_centers():
    seen = past.historical_centers()
    for stage in past.DESIGN:
        past.read_blocks(fit.PRIOR/stage,stage,seen)
    need(len(seen)==100288,"incorrect historical center count")
    return seen


def full_replay(row, domain, winner, block, cell, cached_example):
    family,width,budget = cell
    objective,bounds,minimum,scale = past.cases.make_case(block,family,width)
    hist, results = {}, {}
    for name in ROLES:
        events = []
        def pay(x):
            y=objective(x)
            events.append((x,y))
            return y
        if name=="legacy":
            result=past.run_schedule(past.ROLES[name],pay,bounds,budget)
        elif name=="winner":
            result=policy.run_rule(winner,pay,bounds,budget,capture=True)
        else:
            kernel=past.relief if name=="parent" else past.fixed
            result=kernel.run_rule(past.ROLES[name],pay,bounds,budget,capture=True)
        raw = b"".join(past.old.PAIR.pack(x,y) for x,y in events)
        hist[name]=raw
        results[name]=result
        need(len(events)==budget==result["physical"] and
             (result["x"],result["fun"])==(float(row[name+"_x"]),float(row[name+"_fun"])),
             "replayed cost or solution mismatch")
        if name!="legacy":
            need(result["evaluations_sha256"]==hashlib.sha256(raw).hexdigest(),"wrong numerical digest")
        if cached_example is not None:
            w=cached_example["arms"][name]
            need(w["observations"]==[list(pair) for pair in events] and
                 (name=="legacy" or w["decisions"]==[list(e) for e in result["trace"]]),"archived witness mismatch")
    cutoff=int(row["cutoff"])
    prefix=hist["parent"][:-64]
    scout=hist["parent"][:16*(budget-48)]
    need(all(x.startswith(scout) for x in hist.values()) and
         all(hist[r].startswith(prefix) for r in ROLES if r!="legacy") and
         hist["t2"][:-32]==hist["parent"][:-32] and hist["winner"]==hist["t"+str(cutoff)],
         "different pre-gate or selected paid trajectory")
    restored=results["winner"]["replayed_prefix_calls"]
    need(restored==(budget-4 if cutoff==4 else 0),"wrong number of in-memory observations restored")
    obs=policy.features(list(past.old.PAIR.iter_unpack(prefix)),bounds)
    need(all(float(row[k])==v for k,v in obs.items()) and results["winner"]["chosen_cutoff"]==cutoff,
         "replayed observation features or choice mismatch")
    encoded=json.dumps([domain,block["id"],family,width,budget,winner,cutoff],separators=(",",":")).encode()
    h=hashlib.sha256(b"spiral-opt/gate-followup/case/v1\0"+encoded+b"\0")
    for data in (hashlib.sha256(scout).digest(),hashlib.sha256(prefix).digest(),
                 bytes.fromhex(results["winner"]["decision_sha256"]),bytes.fromhex(results["t"+str(cutoff)]["trace_sha256"])):
        h.update(data)
    for name in ROLES:
        result=results[name]
        gap=max(0.0,(result["fun"]-minimum)/scale)
        h.update(struct.pack(">dddI",result["x"],result["fun"],gap,len(hist[name])//16))
        h.update(hashlib.sha256(hist[name]).digest())
        h.update(bytes(32) if name=="legacy" else bytes.fromhex(result["trace_sha256"]))
    need(h.hexdigest()==row["case_sha256"],"case commitment mismatch")


def audit_stage(folder,stage,selection,seen,replay_all):
    domain,n,seed=SPEC[stage]
    winner=selection["winner"]
    clauses=selection["clauses"]
    summary=json.loads((folder/"summary.json").read_text())
    need(summary["winner"]==winner and summary["selection_sha256"]==LOCK and summary["errors"]==0
         and (summary["stage"],summary["domain"],summary["blocks"],summary["seed"])==(stage,domain,n,seed)
         and summary["source_sha256"]=={p:fit.sha(ROOT/p) for p in study.SOURCES},"wrong stage or source")
    archive=gzip.decompress((folder/"blocks.json.gz").read_bytes())
    need(hashlib.sha256(archive).hexdigest()==summary["blocks_sha256"],"block bytes changed")
    blocks=json.loads(archive)[domain]
    need(blocks==past.old.archived_draws(n,seed,stage),"unexpected block draws")
    centers={b["center"] for b in blocks}
    need(len(centers)==n and centers.isdisjoint(seen),"overlapping centers")
    seen.update(centers)
    raw=folder/"cases.csv.gz"
    need(fit.sha(raw)==summary["raw_sha256"] and fit.sha(folder/"examples.json.gz")==summary["examples_sha256"],
         "archive hash mismatch")
    examples=past.decompress_json(folder/"examples.json.gz")
    cells=past.expected_cells(domain)
    need(len(examples)==1 and examples[0]["block"]==0 and examples[0]["domain"]==domain
         and (examples[0]["family"],examples[0]["width"],examples[0]["budget"])==cells[0],"wrong witness identity")
    hits={r:Counter() for r in ROLES}
    counts,by_family,by_region=Counter(),{f:Counter() for f,_,_ in cells},{}
    vectors={(r,k):[] for r in past.ROLES for k in TARGETS}
    replays=paid=total=0
    witnessed=set()
    with gzip.open(raw,"rt",newline="") as f:
        records=csv.DictReader(f)
        need(tuple(records.fieldnames)==study.FIELDS,"unexpected record format")
        for b,block in enumerate(blocks):
            sums=Counter()
            for j,(family,width,budget) in enumerate(cells):
                row=next(records)
                need((int(row["block"]),row["family"],float(row["width"]),int(row["budget"]))==
                     (block["id"],family,width,budget),"missing, duplicate or wrong case")
                v={k:float(row[k]) for k in policy.original.FEATURE_NAMES}
                need(all(math.isfinite(x) for x in v.values()) and past.old.check_digest(row["case_sha256"]),
                     "nonfinite feature or invalid case commitment")
                flags=tuple(predicate(group,v) for group in clauses)
                early=any(flags)
                need(int(row["cutoff"])==(4 if early else 2),"gate does not use the measured prefix")
                chosen="t4" if early else "t2"
                need(all(row["winner_"+k]==row[chosen+"_"+k] for k in ("x","fun","gap","physical")),
                     "selected branch differs from winner")
                obj,bounds,minimum,scale=past.cases.make_case(block,family,width)
                local={}
                for r in ROLES:
                    x,y,g=(float(row[r+"_"+k]) for k in ("x","fun","gap"))
                    need(bounds[0]<=x<=bounds[1] and math.isfinite(y) and y==obj(x)
                         and g==max(0.0,(y-minimum)/scale) and int(row[r+"_physical"])==budget,
                         "invalid paid solution or gap")
                    local[r]={k:int(g<=q) for k,q in TARGETS.items()}
                    hits[r].update(local[r])
                    paid+=budget
                for pair in vectors:
                    r,k=pair
                    sums[pair]+=local["winner"][k]-local[r][k]
                diff=local["t4"]["strict"]-local["t2"]["strict"]
                label="+".join(name for name,on in zip(("recent","narrow"),flags) if on) or "wait"
                for t in (counts,by_family[family],by_region.setdefault(label,Counter())):
                    t.update(cases=1,early=early,rescues=bool(early and diff==1),losses=bool(early and diff==-1),
                             t4_only=diff==1,t2_only=diff==-1)
                key=(label,diff)
                sampled=(b in (0,n//2,n-1) and j in (0,5,10,15)) or key not in witnessed
                if replay_all or sampled:
                    full_replay(row,domain,winner,block,cells[j],examples[0] if b==j==0 else None)
                    replays+=1
                    witnessed.add(key)
                total+=1
            for pair in vectors:
                vectors[pair].append(sums[pair])
        need(next(records,None) is None,"extra measured cases")
    need(total==summary["matched_cases"]==n*16 and len(ROLES)*total==summary["physical_runs"]
         and paid==summary["paid_objective_calls"],"wrong global ledger")
    need(hits==summary["hits"] and counts==summary["routing"] and by_family==summary["families"],"wrong hit counts")
    paired={}
    for r in past.ROLES:
        paired[r]={}
        for k in TARGETS:
            v=vectors[r,k]
            mean=statistics.mean(v)/16
            err=Z*statistics.stdev(v)/(16*math.sqrt(n))
            saved=summary["paired"][r][k]
            ci=[mean-err,mean+err]
            need(abs(saved["gain"]-mean)<1e-14 and all(abs(a-b)<1e-14 for a,b in zip(saved["ci99"],ci))
                 and saved["nonzero_blocks"]==sum(d!=0 for d in v),"incorrect uncertainty")
            paired[r][k]=(mean,ci)
    checks=dict(strict_lower_positive_vs_t2=paired["t2"]["strict"][1][0]>0,
                coarse_lower_positive_vs_legacy=paired["legacy"]["primary"][1][0]>0,
                coarse_point_at_least_parent=paired["parent"]["primary"][0]>=0,
                coarse_lower_above_margin_vs_t2=paired["t2"]["primary"][1][0]>-.0005)
    need(checks==summary["checks"] and all(checks.values())==summary["passed"],"incorrect verdict")
    return dict(stage=stage,center_count=n,matched_cases=total,physical_runs=total*5,paid_objective_calls=paid,
                replayed_matched_cases=replays,region_diagnostics=by_region,checks=checks,
                passed=all(checks.values()),summary_sha256=fit.sha(folder/"summary.json"),raw_sha256=summary["raw_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("--development",type=Path,default=fit.PRIOR/"followup/development")
    p.add_argument("--first-cases",type=Path,help="also compare every training difference to the original raw data")
    p.add_argument("--replay-all",action="store_true",help="regenerate all five full paid histories for every case")
    p.add_argument("--write",type=Path)
    a=p.parse_args()
    selected=review_selection(a.development,a.first_cases)
    seen=prepare_centers()
    stages=[audit_stage(a.results/s,s,selected,seen,a.replay_all) for s in SPEC]
    report=dict(python=platform.python_version(),platform=platform.platform(),verifier_sha256=fit.sha(Path(__file__)),
                first_raw_compared=bool(a.first_cases),prior_centers=100288,fresh_centers=len(seen)-100288,
                development_policies=selected["policies"],winner=selected["winner"],selection_sha256=LOCK,stages=stages)
    output=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if a.write:
        with a.write.open("x") as f:
            f.write(output)
    print(output,end="")
