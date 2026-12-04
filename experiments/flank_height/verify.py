"""Verify exterior-height training, fresh solution tables, paired inference and paid choices."""
import argparse
from bisect import insort
from collections import Counter
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import math
from operator import ge, le
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments import affine_finish, flank_gate, flank_height, gate_correction
from experiments.flank_gate import audit_training as calibration, development as dev, verify as first
from experiments.flank_height import fit, solver, study

c=study.c; need=c.require
SEEDS={"affine-a":202612050601,"affine-b":202612050602,"familiar-a":202612050603,"familiar-b":202612050604}
FEATURES=("across","edge_height","outer_strength","radius")
HERE=Path(__file__).resolve()


def use_v(values):
    return (values["edge_height"]<=.97 and values["outer_strength"]<=.75) or (values["radius"]>=.45 and values["across"]>=.8)


def observed_features(prefix,bounds,budget):
    """Compute the four selected quantities directly from the paid geometric secants."""
    points=dict(prefix); xs=sorted(points); i=min(range(len(xs)),key=lambda j:points[xs[j]])
    if i==0 or i==len(xs)-1: return None
    b=xs[i]; lo=points[b]; hi=max(points.values())
    if min(points[xs[i-1]],points[xs[i+1]])<=lo: return None
    span=hi-lo; half=1. if math.isfinite(span) else .5
    def h(j): return (points[xs[j]]*half-lo*half)/(hi*half-lo*half)
    l=xs[i-1]; r=xs[i+1]
    sl=h(i-1)/(b-l); sr=h(i+1)/(r-b)
    outers=[(h(i-2)-h(i-1))/(l-xs[i-2]) if i>=2 else 0.,
            (h(i+2)-h(i+1))/(xs[i+2]-r) if i+2<len(xs) else 0.]
    steep=max(sl,sr); opposite=outers[1] if sl>=sr else outers[0]
    across=min(steep,opposite)/max(steep,opposite) if min(steep,opposite)>0 else 0.
    exterior=max(0.,*outers)
    return dict(across=across,edge_height=max((h(j) for j in (i-2,i+2) if 0<=j<len(xs)),default=0.),
                outer_strength=exterior/(steep+exterior),radius=max(b-l,r-b)/(bounds[1]-bounds[0])*(budget-49))


def training(selection):
    m=json.loads((selection/"selection.json").read_text())
    need(study.load_lock(selection/"selection.json")==m["winner"] and
         all(c.sha(selection/n)==v for n,v in m["files"].items()),"height training file mismatch")
    with gzip.open(selection/"features.csv.gz","rt",newline="") as f: rows=list(csv.DictReader(f))
    pos=[[] for _ in range(10)]; neg=[[] for _ in pos]
    by_id={}; breakdown={}
    for index,r in enumerate(rows):
        key=r["cohort"],int(r["block"]),r["family"],float(r["width"]),int(r["budget"])
        need(key not in by_id and r["strict"] in ("-1","0","1") and r["coarse"] in ("-1","0","1"),"training row")
        by_id[key]=r
        for level in ("coarse","strict"):
            sign=int(r[level])
            if not sign: continue
            dest=pos if sign==1 else neg
            if key[0] in ("expanded","familiar"):
                j=0 if key[0]=="familiar" else 1+key[1]%2
                dest[j+(5 if level=="coarse" else 0)].append(index)
            elif level=="coarse": dest[8+int(key[0]=="affine-b")].append(index)
            elif key[2]=="cusp": dest[3+int(key[0]=="affine-b")].append(index)
            accepted=use_v({k:float(r[k]) for k in FEATURES})
            for group in [key[2],"all"]:
                acc=breakdown.setdefault(key[0]+"/"+group,Counter())
                acc[f"{level}_{'v' if sign>0 else 'p'}_only_used_{'v' if accepted else 'p'}"]+=1
    need(breakdown==m["breakdown"],"wrong height recovery counts")
    # Check the complete feature extension, including the paid-prefix hash, against the historical public solvers.
    checked=0
    for cohort in dev.COHORTS:
        folder=study.slopes.RESULTS/"development"/cohort
        need(c.sha(folder/"summary.json")==m["cohort_summaries"][cohort],"historical cohort changed")
        domain="affine" if cohort.startswith("affine") else "familiar"
        panels=c.read_json_gz(dev.source(cohort)/"blocks.json.gz")[domain]
        with gzip.open(folder/"differences.csv.gz","rt",newline="") as f:
            for prev in csv.DictReader(f):
                i=int(prev["block"]); family=prev["family"]; w=float(prev["width"]); b=int(prev["budget"])
                row=by_id[cohort,i,family,w,b]
                fct,bounds,minimum,scale=c.make_case(panels[i],family,w)
                v=affine_finish.run_locked(fct,bounds,b,capture=True); prefix=v["observations"][:-1]
                obs=observed_features(prefix,bounds,b)
                need(obs is not None and all(math.isclose(float(row[k]),x,rel_tol=1e-12,abs_tol=1e-14) for k,x in obs.items()) and
                     v["decision"]["prefix_sha256"]==row["prefix_sha256"] and all(row[k]==prev[k] for k in fit.GEOMETRY if k!="edge_height") and
                     row["coarse"]==prev["coarse"] and row["strict"]==prev["strict"],"height feature replay differs")
                checked+=1
    need(checked==len(rows)==m["discordant"],"missing historical rows")
    bits=lambda ids:sum(1<<i for i in ids)
    weight=[(bits(p),bits(n)) for p,n in zip(pos,neg)]
    @lru_cache(maxsize=65536)
    def effects(mask):
        return tuple((mask&p).bit_count()-(mask&n).bit_count() for p,n in weight)
    allmask=(1<<len(rows))-1; whole=effects(allmask)
    atoms={name:bits(i for i,r in enumerate(rows) if (ge if op=="ge" else le)(float(r[k]),t)) for name,(k,op,t) in solver.ATOMS.items()}
    seen=set(); top=[]; eligible=0
    with gzip.open(selection/"scores.csv.gz","rt",newline="") as f:
        data=csv.reader(f);need(next(data)==["rule","tests",*calibration.COLS],"score columns")
        for row in data:
            name=row[0];need(name not in seen,"repeated height rule");seen.add(name)
            if name in ("native","always-v"):
                n=0;mask=0 if name=="native" else allmask
            else:
                groups=[group.split("&") for group in name.split("|")]; n=2*len(groups); mask=0
                need(n in (2,4) and all(len(g)==2 for g in groups),"height rule arity")
                for a,b in groups: mask|=atoms[a]&atoms[b]
            values=effects(mask); need((n,*values)==tuple(map(int,row[1:])),"independent height score mismatch")
            k=calibration.ranking_key(values,whole,n,name);eligible+=not k[0]
            if len(top)<100 or k<top[-1][0]:
                insort(top,(k,values)); del top[100:]
    need(seen=={name for name,_ in solver.rule_groups()} and len(seen)==m["candidates"]==67538 and eligible==m["eligible"] and
         top[0][0][-1]==m["winner"] and list(top[0][1])==m["selected_effects"] and list(whole)==m["unconditional_effects"],
         "height grid or rank differs")
    with gzip.open(selection/"top.csv.gz","rt",newline="") as f:
        table=csv.reader(f);next(table)
        for i,(r,(k,vec)) in enumerate(zip(table,top,strict=True),1):need(r==list(map(str,(i,k[-1],k[-2],*vec))),"top table differs")
    return dict(winner=m["winner"],verified_rules=len(seen),eligible=eligible,development_cases=5767168,
                replayed_discordant_prefixes=checked,historic_native_net=m["selected_effects"][0],historic_v_net=whole[0],
                verifier_sha256=c.sha(HERE))


def verify_case(row,fun,bounds,minimum,scale):
    p,n,v,vote,points,gaps=first.decode(row)
    if row["edge_height"]=="":
        need(all(row[k]=="" for k in FEATURES) and not vote and n==v,"missing height geometry")
    else:
        evidence={k:float(row[k]) for k in FEATURES}
        need(evidence["radius"]>=0 and all(0<=evidence[k]<=1 for k in FEATURES if k!="radius") and
             use_v(evidence)==vote,"exterior height vote mismatch")
    need((not row["v_last"])==(n==v) and all(bounds[0]<=x<=bounds[1] for x in (p,n,v,*points.values())),"point bounds")
    values={x:fun(x) for x in {p,n,v,*points.values()}}
    for r,x in points.items():
        norm=(values[x]-minimum)/scale
        need(math.isfinite(norm) and norm>=-1e-11 and gaps[r]==max(0.,norm),"height result gap mismatch")
    for r,last in (("parent",n),("v",v),("gate",v if vote else n)):
        need(points[r]==(last if values[last]<values[p] else p),"height final choice mismatch")
    return vote,n!=v,gaps


def replay(block,cells,rows,domain,example):
    ledger=hashlib.sha256(b"spiral-opt/flank-height/block/v1\0"+first.canonical([domain,flank_height.LOCKED_RULE,block])+b"\0")
    for j,(cell,row) in enumerate(zip(cells,rows,strict=True)):
        fam,width,B=cell;fx,bounds,mn,scale=c.make_case(block,fam,width)
        p,n,v,vote,points,gaps=first.decode(row); chosen=v if vote else n; cutoff=int(row["cutoff"])
        ledger.update(first.canonical([fam,width,B,cutoff,int(vote),n,v,chosen])+b"\0")
        histories={}; parent_digest=None
        for r in first.ROLES:
            xy=[]
            def charge(x):
                y=fx(x);xy.append((x,y));return y
            if r in ("t2","t4"):
                res=first.old.fixed_check.fixed.run_rule(r+"-vertex",charge,bounds,B,capture=True)
            else:
                engine={"v":affine_finish,"gate":flank_height,"parent":gate_correction}[r]
                res=engine.run_locked(charge,bounds,B,capture=True)
            raw=b"".join(first.PAID.pack(*pair) for pair in xy);histories[r]=raw
            digest=hashlib.sha256(raw).digest(); x,y=min(xy,key=lambda a:a[1]); gap=max(0.,(y-mn)/scale)
            need(len(xy)==B==res["physical"]==res["logical"] and not res["cache_hits"] and digest.hex()==res["evaluations_sha256"]
                 and (x,y,gap)==(res["x"],res["fun"],gaps[r]) and points[r]==x,"height physical replay")
            if r=="parent": parent_digest=res["decision_sha256"]
            if r in ("gate","v"):
                d=res["decision"]; dh=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+first.canonical(d)).digest()
                need(res["observations"]==xy and d["parent_decision_sha256"]==parent_digest and d["cutoff"]==cutoff and
                     d["prefix_sha256"]==hashlib.sha256(raw[:-16]).hexdigest() and d["native"]==n and d["picked"]==xy[-1][0]==
                     (chosen if r=="gate" else v) and dh.hex()==res["decision_sha256"] and
                     hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+digest+dh).hexdigest()==res["trace_sha256"],
                     "height decision hash or coordinate")
                if r=="gate":
                    obs=observed_features(xy[:-1],bounds,B)
                    need((obs is None)==(d["valley"] is None),"height interior bracket")
                    if obs:
                        need(all(float(row[k])==d["valley"][k] and math.isclose(float(row[k]),z,rel_tol=1e-12,abs_tol=1e-14)
                                 for k,z in obs.items()),"height direct geometric replay differs")
                if j==0 and example: need(json.loads(first.canonical(d))==example["decisions"][r],"height example decision")
            ledger.update(struct.pack(">dddI",x,y,gap,B));ledger.update(digest);ledger.update(bytes.fromhex(res["trace_sha256"]))
            if j==0 and example:
                need(example["arms"][r]==dict(observations=[list(t) for t in xy],x=x,fun=y,gap=gap,trace_sha256=res["trace_sha256"],
                                              evaluations_sha256=digest.hex()),"height example trajectory")
        pr=histories["parent"];need(histories["t"+str(cutoff)]==pr and pr[:-16]==histories["v"][:-16]==histories["gate"][:-16] and
             histories["gate"]==histories["v" if vote else "parent"] and min(first.PAID.iter_unpack(pr[:-16]),key=lambda e:e[1])[0]==p and
             all(raw.startswith(pr[:16*(B-48)]) for raw in histories.values()),"height matched fork")
    need(ledger.hexdigest()==rows[-1]["block_sha256"],"height block commitment")


panel=study.using(first.panel,SEEDS=SEEDS,FEATURES=FEATURES,flank_gate=flank_height,verify_case=verify_case,replay=replay,
                  study=SimpleNamespace(BASE=study.slopes.BASE,OUTCOMES=study.slopes.OUTCOMES,SOURCES=study.SOURCES),__file__=str(HERE))


def assemble(root,initial,train,panels):
    def earlier():
        seen=first.known_centers()
        for name,seed in first.SEEDS.items():
            domain=name.split("-")[0];split="transfer" if domain=="affine" else "confirm"
            first.old.prior_check.reconcile_blocks(initial/name/"blocks.json.gz",split,domain,first.N,seed,seen)
        need(len(seen)==1345472,"first campaign centers")
        return seen
    need(train["verifier_sha256"]==c.sha(HERE),"wrong training auditor")
    result=study.using(first.assemble,SEEDS=SEEDS,known_centers=earlier,flank_gate=flank_height,
                       audit_training=SimpleNamespace(__file__=str(HERE)),__file__=str(HERE))(root,train,panels)
    result["historic_full_recovery"]=train["historic_native_net"]>=0
    result["joint_pass"]=result["joint_pass"] and result["historic_full_recovery"]
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("results",type=Path);p.add_argument("--panel",choices=SEEDS)
    p.add_argument("--initial",type=Path,default=study.slopes.RESULTS);p.add_argument("--write",type=Path)
    p.add_argument("--replay-all",action="store_true");p.add_argument("--from-audits",type=Path)
    a=p.parse_args()
    if a.panel: out=panel(a.results,a.panel,a.replay_all)
    else:
        if a.from_audits:
            need(not a.replay_all,"full replay and saved audits are distinct")
            tr=json.loads((a.from_audits/"training-audit.json").read_text())
            ps=[json.loads((a.from_audits/(k+"-audit.json")).read_text()) for k in SEEDS]
        else:
            tr=training(study.RESULTS/"selection");ps=[panel(a.results,k,a.replay_all) for k in SEEDS]
        out=assemble(a.results,a.initial,tr,ps)
    if a.write:c.write_json(a.write,out)
    print(json.dumps(out,indent=2))
