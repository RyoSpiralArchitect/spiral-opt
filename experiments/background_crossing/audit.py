"""Independently decode observations and recount gates using integer arithmetic."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct

from experiments.affine_finish.common import sha,write_json
from experiments.background_crossing import design

ROW=struct.Struct("<IBBBB24s")
FEATURE=struct.Struct("<4d")
NAMES=("switches","coarse_saved","coarse_lost","strict_saved","strict_lost","ultra_saved","ultra_lost","recovered","witness_ultra")


def entries(folder,p):
    raw=(folder/(p+".rows")).read_bytes()
    features=(folder/(p+".guards")).read_bytes()
    assert len(raw)//ROW.size==len(features)//FEATURE.size and len(features)%FEATURE.size==len(raw)%ROW.size==0
    for (center,slot,parent,vertex,pad,models),(linear,quad,smooth,span) in zip(ROW.iter_unpack(raw),FEATURE.iter_unpack(features)):
        assert not pad
        tol=next((i for i,power in enumerate((36,24,14)) if 0<=linear<=2.**-power),3)
        geometry=0 if span<0 else 3 if 8<=span<8.5 else 2 if 8<=span<9 else 1
        yield center,(slot,parent,vertex,models,tol,quad>2.**-12,smooth>2.**-12,geometry)


def decision(idx,key):
    _,parent,_,models,tol,q,s,reach=key
    if idx==0: return parent,False
    if idx<=90:
        n=idx-1;action=n%3; window=(n//3)%5; model=n//15
    else:
        n=idx-91;action=n%3;span=(n//3)%4;veto=(n//12)%3;tolerance=(n//36)%3;window=n//108;model=0
        if tol>tolerance or reach<span or (veto==1 and not q) or (veto==2 and not s):
            return parent,False
    floor,actions,cats,_=models[4*model:4*model+4]
    if floor>window or not ((actions>>action)&1): return parent,False
    return (cats>>(2*action))&3,True


def history(work):
    base=json.loads((work/"development.json").read_text())["candidates"]
    ext=json.loads((work/"guard-development.json").read_text())["candidates"]
    primary=set(design.parent.PRIMARY)
    tables={p:Counter(key for _,key in entries(work/"guard-dev",p)) for p in design.PANELS}
    checked={}
    for record in base+ext[1:]:
        idx=record["id"]; scores=[];losses=0
        for p,counts in tables.items():
            n=Counter()
            for key,count in counts.items():
                slot,pc,vc=key[:3];c,use=decision(idx,key)
                witness=slot in primary and pc<2<=vc
                vals=(witness,witness and c>=2,witness and c>=3,slot in primary and pc<2<=c,pc<1<=c,use,c<2<=pc,c<1<=pc)
                for name,yes in zip(("witness","recovered","witness_ultra","primary_strict","all_coarse","switches","strict_lost","coarse_lost"),vals):
                    if yes: n[name]+=count
            expected=record["panels"][p]
            assert {name:n[name] for name in expected}==expected,(p,idx)
            scores.append(n)
            losses+=n["strict_lost"]+n["coarse_lost"]
        assert record["safe"]==(losses==0)
        if not losses and idx>90 and (idx-91)%3<2 and min(v["recovered"] for v in scores)>0:
            checked[idx]=(min(Fraction(v["recovered"],v["witness"]) for v in scores),sum(v["primary_strict"] for v in scores),
                          sum(v["witness_ultra"] for v in scores),sum(v["all_coarse"] for v in scores),
                          -sum(v["switches"] for v in scores),-idx)
    lock=json.loads((work/"guard-selection.json").read_text())
    winner=max(checked,key=checked.get) if checked else 0
    assert winner==lock["candidate"]
    return dict(unique_candidates=len(base)+len(ext)-1,center_panels=len(tables),winner=winner,independent_integer_recount=True)


def fresh(work,folder,p):
    path=work/(p+".json");score=json.loads(path.read_text())
    rules=sorted(set(score["rules"].values()))
    branches=score["branches"]
    counts={idx:defaultdict(Counter) for idx in rules}
    cond={s:[] for s in range(54)}
    reference=branches[str(rules[0])]["blocks"]
    for name,b in reference.items():
        for slot in b["slots"]: cond[slot].append(name)
    squares=Counter();delta=Counter();last=None
    grouped=Counter()
    for center,key in entries(folder,p):
        slot,pc,vc=key[:3];grouped[slot]+=1
        if last!=center:
            for k,v in delta.items(): squares[k]+=v*v
            delta.clear();last=center
        for idx in rules:
            c,use=decision(idx,key);v=counts[idx][slot]
            vals=(use,pc<1<=c,c<1<=pc,pc<2<=c,c<2<=pc,pc<3<=c,c<3<=pc,pc<2<=vc and c>=2,pc<2<=vc and c>=3)
            for name,hit in zip(NAMES,vals):
                if hit:v[name]+=1
            if idx==score["rules"]["diagnostic"] and c!=pc:
                for name,k in (("strict",2),("coarse",1),("ultra",3)):
                    diff=int(c>=k)-int(pc>=k)
                    for block in cond[slot]:delta[block,name]+=diff
    for k,v in delta.items():squares[k]+=v*v
    for idx in rules:
        for s,rec in enumerate(branches[str(idx)]["per_slot"]):
            assert rec=={name:counts[idx][s][name] for name in NAMES},(idx,s)
    for b,rec in branches[str(score["rules"]["diagnostic"])]["blocks"].items():
        for name in ("coarse","strict","ultra"):
            assert rec[name]["center_squares"]==squares[b,name]
    size=32+54*7*2; totals=[0]*(54*7);h=hashlib.sha256();groups=0
    with (folder/(p+".groups")).open("rb") as stream:
        while row:=stream.read(size):
            assert len(row)==size;groups+=1;h.update(row[:32])
            totals=[a+b for a,b in zip(totals,struct.unpack_from("<378H",row,32))]
    labels=("parent_strict","parent_coarse","parent_ultra","old_v_residual","eligible","distinct","extra")
    for s,b in enumerate(score["base_by_slot"]):
        assert b==dict(zip(labels,totals[7*s:7*s+7])) and b["eligible"]==grouped[s]
    assert h.hexdigest()==score["ordered_groups_sha256"] and groups==score["group_count"]
    return dict(panel=p,counted_rows=sum(grouped.values()),policy_slots=len(rules)*54,groups=groups,
                paired_sums=len(reference)*3,independent_integer_recount=True,score_sha256=sha(path))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path);p.add_argument("--panel");p.add_argument("--folder",type=Path)
    a=p.parse_args()
    report=fresh(a.work,a.folder,a.panel) if a.panel else history(a.work)
    out=a.work/((a.panel if a.panel else "development")+"-audit.json")
    write_json(out,report);print(report,flush=True)
