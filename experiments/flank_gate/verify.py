"""Re-score the complete public tables and independently replay selected or all paid histories."""
import argparse
from array import array
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments import affine_finish, flank_gate, gate_correction
from experiments.affine_finish import common as c, verify as old
from experiments.flank_gate import audit_training, study

need=c.require
PAID=struct.Struct(">dd")
LEVELS=("coarse","strict")
ROLES=("t2","t4","parent","v","gate")
REFS=ROLES[:-1]
SEEDS={"affine-a":202612050501,"affine-b":202612050502,"familiar-a":202612050503,"familiar-b":202612050504}
FEATURES=("across","anywhere","outer_strength")
N=131072
Z=2.5758293035489004


def canonical(x):
    return json.dumps(x,allow_nan=False,separators=(",",":"),sort_keys=True).encode()


def known_centers():
    seen=old.historical()
    for stage,(split,domain,n,seed) in old.SPEC.items():
        old.prior_check.reconcile_blocks(c.RESULTS/stage/"blocks.json.gz",split,domain,n,seed,seen)
    need(len(seen)==821184,"historical center registry")
    return seen


def decode(row):
    p=float(row["prefix_best_x"]); native=float(row["native"])
    v=float(row["v_last"]) if row["v_last"] else native
    coords={"p":p,"n":native,"v":v}
    gaps={}; best={}
    for arm in ("t2","t4","v"):
        x,g=(row[arm+suffix] for suffix in ("_x","_gap"))
        point=coords[x] if x in coords else float(x)
        best[arm]=point
        if arm in ("t2","t4"): coords[arm]=point
        gaps[arm]=gaps[g] if g in gaps else float(g)
    need(row["allow_v"] in ("0","1") and row["cutoff"] in ("2","4"),"invalid choice or cutoff")
    vote=row["allow_v"]=="1"
    for out,src in (("parent","t"+row["cutoff"]),("gate","v" if vote else "parent")):
        best[out]=best[src]; gaps[out]=gaps[src]
    return p,native,v,vote,best,gaps


def verify_case(row,fun,bounds,minimum,scale):
    p,n,v,vote,x,gaps=decode(row)
    values=[None if row[k]=="" else float(row[k]) for k in FEATURES]
    if values[0] is None:
        need(values==[None]*3 and v==n and not vote,"missing valley")
    else:
        across,anywhere,strength=values
        need(all(0<=v<=1 for v in values) and ((anywhere>=1-1/65536 or (across<=.75 and strength<=.49))==vote),
             "flank vote differs")
    need(all(bounds[0]<=u<=bounds[1] for u in (p,n,v,*x.values())),"invalid bounded point")
    need((row["v_last"]=="")==(v==n),"inconsistent equal endpoint flag")
    values={u:fun(u) for u in {p,n,v,*x.values()}}
    for r in ("t2","t4","v"):
        normalized=(values[x[r]]-minimum)/scale
        need(math.isfinite(normalized) and normalized>=-1e-11 and gaps[r]==max(0.,normalized),"recorded best value differs")
    for r,last in (("parent",n),("v",v),("gate",v if vote else n)):
        need(x[r]==(last if values[last]<values[p] else p),"final incumbent mismatch")
    return vote,v!=n,gaps


def replay(block,cells,rows,domain,example):
    ledger=hashlib.sha256(b"spiral-opt/flank-gate/block/v1\0"+canonical([domain,flank_gate.LOCKED_RULE,block])+b"\0")
    for j,(cell,row) in enumerate(zip(cells,rows,strict=True)):
        family,width,budget=cell
        fun,bounds,minimum,scale=c.make_case(block,family,width)
        px,native,v,vote,x,gaps=decode(row)
        picked=v if vote else native; k=int(row["cutoff"])
        ledger.update(canonical([family,width,budget,k,int(vote),native,v,picked])+b"\0")
        histories={}; results={}
        for arm in ROLES:
            paid=[]
            def pay(point):
                y=fun(point); paid.append((point,y)); return y
            if arm in ("t2","t4"):
                res=old.fixed_check.fixed.run_rule(arm+"-vertex",pay,bounds,budget,capture=True)
            else:
                engine={"parent":gate_correction,"v":affine_finish,"gate":flank_gate}[arm]
                res=engine.run_locked(pay,bounds,budget,capture=True)
            raw=b"".join(PAID.pack(*t) for t in paid)
            digest=hashlib.sha256(raw).digest()
            bx,val=min(paid,key=lambda a:a[1]); gap=max(0.,(val-minimum)/scale)
            need((bx,val,gap)==(x[arm],res["fun"],gaps[arm]) and bx==res["x"] and
                 digest.hex()==res["evaluations_sha256"] and budget==len(paid)==res["physical"]==res["logical"] and
                 not res["cache_hits"],"solution or physical history mismatch")
            histories[arm]=raw; results[arm]=res
            trace=bytes.fromhex(res["trace_sha256"])
            if arm in ("gate","v"):
                d=res["decision"]
                h=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+canonical(d)).digest()
                need(h.hex()==res["decision_sha256"] and hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+digest+h).digest()==trace
                     and d["prefix_sha256"]==hashlib.sha256(raw[:-16]).hexdigest() and d["parent_decision_sha256"]==
                     results["parent"]["decision_sha256"] and d["cutoff"]==k and d["native"]==native and
                     d["picked"]==paid[-1][0]==(picked if arm=="gate" else v) and res["observations"]==paid,
                     "decision transcript mismatch")
                if arm=="gate":
                    for field in FEATURES:
                        actual=None if d["valley"] is None else d["valley"][field]
                        need(actual==(None if row[field]=="" else float(row[field])),"replayed flank feature")
                if j==0 and example: need(json.loads(canonical(d))==example["decisions"][arm],"published decision mismatch")
            ledger.update(struct.pack(">dddI",bx,val,gap,budget)); ledger.update(digest); ledger.update(trace)
            if j==0 and example:
                ex=example["arms"][arm]
                need(ex==dict(observations=[list(t) for t in paid],x=bx,fun=val,gap=gap,trace_sha256=trace.hex(),
                              evaluations_sha256=digest.hex()),"example physical history differs")
        need(histories["parent"]==histories["t"+str(k)] and histories["parent"][:-16]==histories["gate"][:-16]==
             histories["v"][:-16] and histories["gate"]==histories["v" if vote else "parent"] and
             min(PAID.iter_unpack(histories["parent"][:-16]),key=lambda a:a[1])[0]==px and
             all(h.startswith(histories["parent"][:(budget-48)*16]) for h in histories.values()),"paid forks differ")
    need(ledger.hexdigest()==rows[-1]["block_sha256"],"block digest mismatch")


class Paired:
    def __init__(self):
        self.hits=[0]*5
        self.saved=[0]*4
        self.lost=[0]*4
        self.series=[array("b") for _ in REFS]+[array("h")]
        self.current=[0]*5

    def record(self,hits,deltas):
        for i,h in enumerate(hits): self.hits[i]+=h
        for i,v in enumerate(deltas):
            self.current[i]+=v
            if i<4:
                self.saved[i]+=v>0; self.lost[i]+=v<0

    def close(self):
        for a,v in zip(self.series,self.current): a.append(v)
        self.current=[0]*5

    def compare(self,reported,m):
        need(reported["hits"]==dict(zip(ROLES,self.hits)),"hit totals differ")
        for i,series in enumerate(self.series):
            retention=i==4
            unit=100*m if retention else m
            mean=statistics.mean(series)/unit
            err=Z*statistics.stdev(series)/math.sqrt(len(series))/unit
            if retention:
                stats=reported["retention"]
                need(sum(series)==stats["hundredths"],"retention numerator")
            else:
                stats=reported["paired"][REFS[i]]
                need((sum(series),self.saved[i],self.lost[i],sum(x!=0 for x in series))==
                     (stats["net"],stats["saved"],stats["lost"],stats["nonzero_blocks"]),"discordant pairs differ")
            need(max(abs(a-b) for a,b in zip((mean,mean-err,mean+err),(stats["gain"],*stats["ci99"])))<1e-14,
                 "block-level interval differs")


def criteria(summary):
    def lo(g,level,r):
        s=summary["groups"][g][level]
        return (s["retention"] if r=="retain" else s["paired"][r])["ci99"][0]
    if summary["domain"]=="affine":
        return {"cusp_strict_vs_parent":lo("cusp","strict","parent")>0,"cusp_strict_vs_t4":lo("cusp","strict","t4")>0,
                "cusp_strict_99pct_v":lo("cusp","strict","retain")>=0,"affine_strict_vs_t4":lo("all","strict","t4")>0,
                "affine_coarse_vs_v":lo("all","coarse","v")>-.0001}
    return {"familiar_strict_vs_v":lo("all","strict","v")>0,"familiar_strict_vs_parent":lo("all","strict","parent")>=0,
            "familiar_coarse_vs_parent":lo("all","coarse","parent")>-.0001}


def panel(root,name,full=False):
    folder=root/name; meta=json.loads((folder/"summary.json").read_text())
    domain=name.split("-")[0]; split="transfer" if domain=="affine" else "confirm"
    need((meta["stage"],meta["domain"],meta["split"],meta["seed"],meta["blocks"],meta["winner"],meta["selection_sha256"])==
         (name,domain,split,SEEDS[name],N,flank_gate.LOCKED_RULE,flank_gate.SELECTION_SHA256) and
         meta["sources"]==c.source_hashes(study.SOURCES),"stage or frozen source mismatch")
    for file,key in (("cases.csv.gz","raw_sha256"),("blocks.json.gz","blocks_sha256"),("example.json.gz","example_sha256")):
        need(c.sha(folder/file)==meta[key],"compressed evidence checksum mismatch")
    params=old.prior_check.reconcile_blocks(folder/"blocks.json.gz",split,domain,N,SEEDS[name],set())
    cells=old.fixed_check.expected_cells(domain)
    example=c.read_json_gz(folder/"example.json.gz")
    need((example["block"],example["family"],example["width"],example["budget"])==(0,*cells[0]) and
         set(example["arms"])==set(ROLES),"wrong witness")
    families={cell[0] for cell in cells}
    sizes={"all":16,**{f:4 for f in families},"256":8,"512":8}
    ledger={g:[Paired(),Paired()] for g in sizes}
    routes={g:[0,0,0,0] for g in sizes}
    regular={(N-1)*i//16 for i in range(17)}
    events=set(); sample_ids=[]; total_calls=0
    with gzip.open(folder/"cases.csv.gz","rt",newline="") as f:
        data=csv.DictReader(f)
        need(tuple(data.fieldnames)==(*study.BASE,*FEATURES,*study.OUTCOMES),"unexpected raw fields")
        for i,block in enumerate(params):
            rows=[]; sample=i in regular or full
            for j,(family,width,budget) in enumerate(cells):
                row=next(data); rows.append(row)
                need((int(row["block"]),row["family"],float(row["width"]),int(row["budget"]))==(i,family,width,budget) and
                     (len(bytes.fromhex(row["block_sha256"]))==32 if j==15 else not row["block_sha256"]),"case identity or order")
                vote,distinct,gaps=verify_case(row,*c.make_case(block,family,width))
                names=("all",family,str(budget))
                for g in names:
                    a=routes[g]; a[0]+=1; a[1]+=vote; a[2]+=distinct; a[3]+=vote and distinct
                for ix,threshold in enumerate((.01,.001)):
                    h=tuple(int(gaps[r]<=threshold) for r in ROLES)
                    ds=tuple(h[4]-t for t in h[:4])+(100*(h[4]-h[2])-99*(h[3]-h[2]),)
                    for g in names: ledger[g][ix].record(h,ds)
                    if ix==1:
                        k=(family,vote,distinct,ds[2],ds[3])
                        if k not in events: sample=True; events.add(k)
                total_calls+=5*budget
            for pair in ledger.values():
                for entry in pair: entry.close()
            if sample:
                replay(block,cells,rows,domain,example if i==0 else None); sample_ids.append(i)
        need(next(data,None) is None,"trailing cases")
    for g,m in sizes.items():
        group=meta["groups"][g]
        need(tuple(routes[g])==tuple(group[k] for k in ("cases","allow_v","distinct","changed")) and group["cases"]==N*m,
             "choice totals differ")
        for key,a in zip(LEVELS,ledger[g]): a.compare(group[key],m)
    checks=criteria(meta)
    need(checks==meta["checks"] and all(checks.values())==meta["passed"] and total_calls==meta["paid_objective_calls"] and
         meta["matched_cases"]==16*N and meta["physical_runs"]==80*N,"verdict or cost mismatch")
    return dict(stage=name,matched_cases=N*16,physical_runs=N*80,paid_objective_calls=total_calls,checks=checks,
                passed=all(checks.values()),raw_sha256=meta["raw_sha256"],summary_sha256=c.sha(folder/"summary.json"),
                replayed_blocks=sample_ids,replayed_runs=len(sample_ids)*80,full_replay=full,verifier_sha256=c.sha(Path(__file__)))


def assemble(root,training,panels):
    seen=known_centers()
    prior=len(seen)
    for name,p in zip(SEEDS,panels,strict=True):
        domain=name.split("-")[0]; split="transfer" if domain=="affine" else "confirm"
        old.prior_check.reconcile_blocks(root/name/"blocks.json.gz",split,domain,N,SEEDS[name],seen)
        need(p["stage"]==name and p["summary_sha256"]==c.sha(root/name/"summary.json") and
             p["verifier_sha256"]==c.sha(Path(__file__)),"inconsistent verification file")
    return dict(development=training,panels=panels,historical_centers=prior,fresh_centers=len(seen)-prior,unique_centers=len(seen),
                matched_cases=sum(p["matched_cases"] for p in panels),physical_runs=sum(p["physical_runs"] for p in panels),
                paid_objective_calls=sum(p["paid_objective_calls"] for p in panels),joint_pass=all(p["passed"] for p in panels),
                selection_sha256=flank_gate.SELECTION_SHA256,training_verifier_sha256=c.sha(Path(audit_training.__file__)),
                panel_verifier_sha256=c.sha(Path(__file__)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path); p.add_argument("--panel",choices=SEEDS)
    p.add_argument("--write",type=Path); p.add_argument("--replay-all",action="store_true")
    p.add_argument("--from-audits",type=Path,help="assemble four previously generated panel audits and training-audit.json")
    a=p.parse_args()
    if a.panel: result=panel(a.results,a.panel,a.replay_all)
    else:
        if a.from_audits:
            need(not a.replay_all,"full replay and previously stored audits are distinct modes")
            tr=json.loads((a.from_audits/"training-audit.json").read_text())
            ps=[json.loads((a.from_audits/(name+"-audit.json")).read_text()) for name in SEEDS]
        else:
            tr=audit_training.training(study.RESULTS/"development",study.RESULTS/"selection")
            ps=[panel(a.results,name,a.replay_all) for name in SEEDS]
        result=assemble(a.results,tr,ps)
    if a.write: c.write_json(a.write,result)
    print(json.dumps(result,indent=2))
