"""Score all seven arms on matched centers and retain every predeclared audit direction."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.flank_gate.study import estimate
from experiments.plateau_finish.analysis import decode as previous_scores
from experiments.short_flank import design,lock
from experiments.short_flank.replay import STRIDE


def decode(raw):
    prior=previous_scores(raw&511)
    new=(raw&512)!=0
    if np.any(new&(((raw&192)!=64)|((raw&256)!=0))): raise ValueError("extension overrode an earlier protection")
    return (*prior,np.where(new,prior[1],prior[-1]))


def statistics(pair,freq,cols,n):
    raw=pair[:,cols];width=len(cols)
    def count(mask): return int(freq@mask.sum(axis=1,dtype=np.int64))
    def series(delta,scale=1):
        center=delta.sum(axis=1,dtype=np.int64)
        net=int(freq@center);square=int(freq@(center*center))
        return dict(net=net,sum_squared_center_differences=square,nonzero_centers=int(freq@(center!=0)),
                    **estimate(net,square,n,width*scale))
    def compare(a,b):
        d=a-b
        return dict(saved=count(d>0),lost=count(d<0),**series(d))
    scores=decode(raw)
    record=dict(cases=width*n,short_flank_chosen=count(raw&512!=0),incumbent_plateau_chosen=count(raw&256!=0))
    for label,k in (("coarse",1),("strict",2)):
        hits=[(s>=k).astype(np.int16) for s in scores]
        _,_,c,j,_,inc,z=hits
        orig=c>j;early=orig&(inc!=0);rem=c>inc;oldwin=j>c
        before=count(rem);saved=count(rem&(z!=0));total=count(orig);cum=count(orig&(z!=0))
        record[label]=dict(hits={key:count(vals) for key,vals in zip(design.ROLES,hits,strict=True)},
              new_vs_incumbent=compare(z,inc),new_vs_curvature=compare(z,c),incumbent_vs_curvature=compare(inc,c),
              original_veto_losses=total,prior_cumulative_rescues=count(early),prior_cumulative_kept=count(early&(z!=0)),
              remaining_before=before,additional_recovered=saved,still_missed=before-saved,
              additional_fraction=saved/before if before else None,cumulative_recovered=cum,cumulative_fraction=cum/total if total else None,
              original_veto_wins=count(oldwin),original_veto_wins_kept=count(oldwin&(z!=0)),veto_wins_given_back=count(oldwin&(z==0)),
              residual95_margin=series(100*(z-inc)-95*rem.astype(np.int16),100))
    return record


def gates(groups):
    result={}
    for f in design.FAMILIES:
        s=groups[f]["strict"];t=groups[f]["coarse"]
        criteria=dict(all_incumbent_strict=s["new_vs_incumbent"]["lost"]==0,all_incumbent_coarse=t["new_vs_incumbent"]["lost"]==0)
        if f=="linear_well":
            criteria.update(positive_residual=s["remaining_before"]>0,strict_gain=s["new_vs_incumbent"]["ci99"][0]>0,
                          coarse_net=t["new_vs_incumbent"]["net"]>=0,all_prior_rescues=s["prior_cumulative_rescues"]==s["prior_cumulative_kept"])
        else:
            criteria.update(strict_over_curvature=s["new_vs_curvature"]["ci99"][0]>0,all_veto_wins=s["veto_wins_given_back"]==0)
        result[f]=criteria
    s=groups["linear_well"]["strict"]
    return result,dict(residual95=s["remaining_before"]>0 and s["residual95_margin"]["ci99"][0]>=0,
                       complete_residual=s["remaining_before"]>0 and s["still_missed"]==0)


def summarize(data,name,par):
    n,seed=design.PANELS[name];raw=data/(name+".bin")
    assert par["centers"]==n and par["seed"]==seed and sha(data/(name+".params"))==par["sha256"]
    assert raw.stat().st_size==n//64*STRIDE
    records=np.memmap(raw,mode="r",dtype=np.uint8,shape=(n//64,STRIDE))
    tables=[np.zeros(1024**2,dtype=np.int64) for _ in design.FAMILIES]
    endpoints={};depth_counts=np.zeros((6,25),dtype=np.int64);distinct=0
    def capture(mask,col,event,first):
        ids=np.flatnonzero(mask)
        if len(ids):
            f,w,_=design.CELLS[col];key=f"{name}/{f}/{w}/{event}"
            lo,hi=first+int(ids[0]),first+int(ids[-1])
            a,b,_=endpoints.get(key,(n,-1,col));endpoints[key]=(min(lo,a),max(hi,b),col)
    for pos in range(0,len(records),8192):
        batch=records[pos:pos+8192]
        legacy=batch[:,:384].reshape(-1,6)
        plateau=np.unpackbits(batch[:,384:432],axis=1,bitorder="little").reshape(-1,6)
        depths=batch[:,432:816].reshape(-1,6)
        if np.any((depths!=0)&(depths!=lock.RULE.depth)): raise ValueError("unexpected fixed depth")
        codes=legacy.astype(np.uint16)|(plateau.astype(np.uint16)<<8)|((depths>0).astype(np.uint16)<<9)
        distinct+=int(np.count_nonzero(legacy&16))
        for i in range(3):
            key=codes[:,2*i].astype(np.int32)+(codes[:,2*i+1].astype(np.int32)<<10)
            tables[i]+=np.bincount(key,minlength=1024**2)
        for col in range(6):
            depth_counts[col]+=np.bincount(depths[:,col],minlength=25)
            scores=decode(codes[:,col])
            for label,k in (("coarse",1),("strict",2)):
                z=scores[-1]>=k
                for ref,j in (("incumbent",5),("curvature",2)):
                    h=scores[j]>=k
                    capture(z&~h,col,f"{label}/{ref}/gain",64*pos)
                    capture(h&~z,col,f"{label}/{ref}/loss",64*pos)
            capture((depths[:,col]!=0)&(scores[0]==scores[1]),col,"changed_tie",64*pos)
    groups={}
    for i,(f,table) in enumerate(zip(design.FAMILIES,tables,strict=True)):
        ids=np.flatnonzero(table);pairs=np.column_stack((ids%1024,ids//1024))
        group=statistics(pairs,table[ids],(0,1),n)
        group["widths"]={str(design.CELLS[2*i+j][1]):statistics(pairs,table[ids],(j,),n) for j in (0,1)}
        groups[f]=group
    criteria,stretch=gates(groups)
    selected={(n//64-1)*i//8 for i in range(9)};ex={}
    for k,(a,b,col) in endpoints.items(): selected.update((a//64,b//64));ex[k]=[name,a,col]
    pay=n*6*256
    return (dict(panel=name,centers=n,seed=seed,cases=n*6,groups=groups,criteria=criteria,stretch=stretch,
                 passed=all(all(v.values()) for v in criteria.values()),paid_per_solver=pay,seven_logical_calls=7*pay,
                 distinct_final_offers=distinct,physical_fork_calls=pay+distinct,parameter_sha256=par["sha256"],
                 raw_sha256=sha(raw),selection_sha256=lock.SELECTION_SHA256,
                 accepted_depths_by_cell=[{str(k):int(v) for k,v in enumerate(row) if v} for row in depth_counts]),sorted(selected),ex)


def analyze(data):
    params=json.loads((data/"parameters.json").read_text())["panels"];plan={};examples={}
    for name in design.PANELS:
        record,plan[name],more=summarize(data,name,params[name]);examples.update(more)
        write_json(data/(name+".json"),record);print(name,record["criteria"],flush=True)
    write_json(data/"audit-groups.json",plan);write_json(data/"example-ids.json",examples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    analyze(p.parse_args().data)
