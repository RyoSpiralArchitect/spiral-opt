"""Paired family/width counts and center-clustered inference for the three band policies."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.flank_gate.study import estimate
from experiments.inner_band import design,lock
from experiments.inner_band.overlay import GROUP_BYTES
from experiments.short_flank.analysis import decode as parent_scores

COMPARE=((9,6),(8,6),(7,6),(9,8),(9,7),(8,7),(9,2),(8,2),(6,2))
BASE=8192


def key(i,j):
    return design.ROLES[i]+"_vs_"+design.ROLES[j]


def scores(codes):
    earlier=parent_scores(codes&1023)
    mask=[(codes&flag)!=0 for flag in (1024,2048,4096)]
    assert not np.any(mask[0]&(((codes&240)!=112)|((codes&768)!=0)))
    assert not np.any((mask[1]|mask[2])&~mask[0])
    return (*earlier,*(np.where(m,earlier[1],earlier[-1]) for m in mask))


def statistics(codes,weights,n):
    width=codes.shape[1]
    def count(mask):
        return int(weights@mask.sum(axis=1,dtype=np.int64))
    def series(delta,multiple=1):
        at_center=delta.sum(axis=1,dtype=np.int64)
        net=int(weights@at_center);squares=int(weights@(at_center**2))
        return dict(net=net,squares=squares,nonzero_centers=int(weights@(at_center!=0)),**estimate(net,squares,n,width*multiple))
    def compare(a,b):
        return dict(saved=count(a>b),lost=count(a<b),**series(a-b))
    record=dict(cases=n*width,choices={role:count((codes&flag)!=0) for role,flag in zip(design.ROLES[-3:],(1024,2048,4096),strict=True)})
    categories=scores(codes)
    for label,k in (("strict",2),("coarse",1)):
        hits=[(c>=k).astype(np.int16) for c in categories]
        c,j,plateau,old=hits[2],hits[3],hits[5],hits[6]
        missed=(c>old);orig=(c>j);old_rescued=orig&(old==1);veto_wins=j>c;recent=old>plateau
        row=dict(hits={name:count(v) for name,v in zip(design.ROLES,hits,strict=True)},
                 comparisons={key(i,h):compare(hits[i],hits[h]) for i,h in COMPARE},
                 original_veto_losses=count(orig),parent_rescues=count(old_rescued),remaining=count(missed),
                 original_veto_wins=count(veto_wins),original_veto_wins_kept_by_parent=count(veto_wins&(old==1)),
                 previous_short_flank_uplift=count(recent),policies={})
        for i in (7,8,9):
            z=hits[i]
            add=count(missed&(z==1));cum=count(orig&(z==1))
            row["policies"][design.ROLES[i]]=dict(additional=add,still_missed=count(missed)-add,
                fraction=add/count(missed) if count(missed) else None,cumulative=cum,
                cumulative_fraction=cum/count(orig) if count(orig) else None,
                previous_rescues_retained=count(old_rescued&(z==1)),veto_wins_retained=count(veto_wins&(z==1)),
                previous_short_flank_uplift_retained=count(recent&(z==1)),
                margins={str(target):series(100*(z-old)-target*missed.astype(np.int16),100) for target in (90,95)})
        record[label]=row
    return record


def gates(groups,mode):
    criteria={}
    for fam,row in groups.items():
        s=row["strict"];t=row["coarse"];p=s["policies"][mode]
        parent_key=mode+"_vs_short_flank"
        gs=dict(no_strict_losses=s["comparisons"][parent_key]["lost"]==0,
                no_coarse_losses=t["comparisons"][parent_key]["lost"]==0)
        if fam=="linear_well":
            gs.update(remaining_positive=s["remaining"]>0,strict_gain=s["comparisons"][parent_key]["ci99"][0]>0,
                      all_prior_rescues=p["previous_rescues_retained"]==s["parent_rescues"])
        else:
            gs.update(all_original_veto_wins=p["veto_wins_retained"]==s["original_veto_wins"],
                      strict_over_curvature=s["comparisons"][mode+"_vs_curvature"]["ci99"][0]>0)
        criteria[fam]=gs
    linear=groups["linear_well"]["strict"]
    p=linear["policies"][mode]
    stretch={str(q):linear["remaining"]>0 and p["margins"][str(q)]["ci99"][0]>=0 for q in (90,95)}
    stretch["full"]=linear["remaining"]>0 and p["still_missed"]==0
    return dict(passed=all(all(v.values()) for v in criteria.values()),criteria=criteria,stretch=stretch)


def analyze(data,panel):
    n,seed=design.PANELS[panel]
    source=data/(panel+".combined")
    over=json.loads((data/(panel+"-overlay.json")).read_text())
    assert source.stat().st_size==n//64*GROUP_BYTES and sha(source)==over["combined_sha256"] and over["selection_sha256"]==lock.DIGEST
    raw=np.memmap(source,mode="r",dtype=np.uint8,shape=(n//64,GROUP_BYTES))
    tables=[Counter() for _ in design.FAMILIES];ends={};distinct=0
    def observe(mask,event,col,first):
        ids=np.flatnonzero(mask)
        if len(ids):
            f,w,_=design.CELLS[col];name=f"{f}/{w}/{event}"
            low,high,_=ends.get(name,(n,-1,col))
            ends[name]=min(low,first+int(ids[0])),max(high,first+int(ids[-1])),col
    for start in range(0,len(raw),2048):
        part=raw[start:start+2048]
        old=part[:,:384].reshape(-1,6)
        distinct+=int(np.count_nonzero(old&16))
        def bitfield(pos):
            return np.unpackbits(part[:,pos:pos+48],axis=1,bitorder="little").reshape(-1,6).astype(np.uint16)
        val=old.astype(np.uint16)|(bitfield(384)<<8)|(((part[:,432:816].reshape(-1,6)>0).astype(np.uint16))<<9)
        for i in range(3):
            val|=bitfield(848+48*i)<<(10+i)
        for i,table in enumerate(tables):
            binary=val[:,2*i].astype(np.uint32)+BASE*val[:,2*i+1].astype(np.uint32)
            u,c=np.unique(binary,return_counts=True)
            table.update(dict(zip(map(int,u),map(int,c),strict=True)))
        for col in range(6):
            z=val[:,col];h=scores(z)
            band=(z&1024)!=0
            observe(band,"band",col,64*start)
            for i,flag in ((8,2048),(9,4096)):
                active=(z&flag)!=0
                observe(active&(h[0]==h[1]),design.ROLES[i]+"/tied_move",col,64*start)
                observe(band&~active,design.ROLES[i]+"/declined",col,64*start)
            for label,k in (("strict",2),("coarse",1)):
                for i,j in COMPARE[:4]:
                    a,b=h[i]>=k,h[j]>=k
                    observe(a&~b,label+"/"+key(i,j)+"/gain",col,64*start)
                    observe(~a&b,label+"/"+key(i,j)+"/loss",col,64*start)
                if col<2:
                    observe((h[2]>=k)&(h[9]<k),label+"/linear_remaining",col,64*start)
    groups={}
    for fam,table in zip(design.FAMILIES,tables,strict=True):
        assert sum(table.values())==n
        ids=np.array(list(table),dtype=np.uint32)
        pairs=np.column_stack((ids%BASE,ids//BASE))
        freq=np.array(list(table.values()),dtype=np.int64)
        group=statistics(pairs,freq,n)
        group["widths"]={str(w):statistics(pairs[:,j:j+1],freq,n) for j,w in enumerate((.015,.06))}
        groups[fam]=group
    checks={mode:gates(groups,mode) for mode in ("inner_shape","exterior_window")}
    edge="inner_shape_vs_exterior_window"
    advantage=dict(strict_linear_ci_positive=groups["linear_well"]["strict"]["comparisons"][edge]["ci99"][0]>0,
        zero_control_losses=all(groups[f][lev]["comparisons"][edge]["lost"]==0 for f in design.FAMILIES[1:] for lev in ("coarse","strict")))
    plan={(n//64-1)*i//8 for i in range(9)}
    examples={}
    for name,(first,last,col) in ends.items():
        plan.update((first//64,last//64));examples[name]=[first,col]
    pay=6*n*256
    result=dict(panel=panel,seed=seed,centers=n,cases=6*n,groups=groups,gates=checks,inner_over_exterior=advantage,
                paid_per_solver=pay,ten_logical_calls=10*pay,distinct_final_offers=distinct,shared_physical_calls=pay+distinct,
                combined_sha256=over["combined_sha256"],selection_sha256=lock.DIGEST,audit_groups=sorted(plan),example_ids=examples)
    write_json(data/(panel+".json"),result)
    print(panel,{k:v["passed"] for k,v in checks.items()},advantage,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel")
    a=p.parse_args();analyze(a.data,a.panel)
