"""Count paired threshold changes and the fraction of the previous residual recovered."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.flank_gate.study import estimate
from experiments.plateau_finish import design,lock
from experiments.plateau_finish.replay import STRIDE


def decode(code):
    p=code&3
    v=(code>>2)&3
    distinct=(code&16)!=0
    c=(code&32)!=0
    veto=(code&64)!=0
    bilateral=(code&128)!=0
    protect=(code&256)!=0
    if (np.any((p==3)|(v==3)) or np.any(~distinct&(p!=v)) or np.any(veto&(~c|~distinct))
            or np.any(bilateral&~veto) or np.any(protect&(~veto|bilateral))):
        raise ValueError("invalid shared case or plateau decision")
    return (p,v,np.where(c,v,p),np.where(c&~veto,v,p),np.where(c&(~veto|bilateral),v,p),
            np.where(c&(~veto|bilateral|protect),v,p))


def statistics(pair,freq,cols,n):
    width=len(cols)
    raw=pair[:,cols]
    scores=decode(raw)
    def count(values):
        return int(freq@values.sum(axis=1,dtype=np.int64))
    def series(delta,scale=1):
        x=delta.sum(axis=1,dtype=np.int64)
        net=int(freq@x)
        sq=int(freq@(x*x))
        return dict(net=net,sum_squared_center_differences=sq,nonzero_centers=int(freq@(x!=0)),
                    **estimate(net,sq,n,width*scale))
    def compare(a,b):
        delta=a-b
        return dict(saved=count(delta>0),lost=count(delta<0),**series(delta))
    groups=dict(cases=n*width,bilateral_protected=count((raw&128)!=0),plateau_protected=count((raw&256)!=0))
    for target,level in (("coarse",1),("strict",2)):
        hits=[(s>=level).astype(np.int16) for s in scores]
        _,_,c,j,r,z=hits
        original=c>j
        earlier=original&(r!=0)
        residual=c>r
        won=j>c
        opportunities=count(residual)
        rescued=count(residual&(z!=0))
        cumulative=count(original&(z!=0))
        orig_total=count(original)
        groups[target]=dict(hits={name:count(h) for name,h in zip(design.ROLES,hits,strict=True)},
              new_vs_bilateral=compare(z,r),new_vs_curvature=compare(z,c),bilateral_vs_veto=compare(r,j),
              prior_veto_vs_curvature=compare(j,c),remaining_before=opportunities,additional_recovered=rescued,
              still_missed=opportunities-rescued,additional_recovery_fraction=rescued/opportunities if opportunities else None,
              original_veto_losses=orig_total,previous_bilateral_rescues=count(earlier),previous_rescues_kept=count(earlier&(z!=0)),
              cumulative_recovered=cumulative,cumulative_fraction=cumulative/orig_total if orig_total else None,
              original_veto_wins=count(won),original_veto_wins_kept=count(won&(z!=0)),veto_wins_given_back=count(won&(z==0)),
              residual95_margin=series(100*(z-r)-95*residual.astype(np.int16),100))
    return groups


def checks(groups):
    criteria={}
    for f in design.FAMILIES:
        s,t=(groups[f][k] for k in ("strict","coarse"))
        tests=dict(all_incumbent_strict=s["new_vs_bilateral"]["lost"]==0,all_incumbent_coarse=t["new_vs_bilateral"]["lost"]==0)
        if f=="linear_well":
            tests.update(positive_residual=s["remaining_before"]>0,strict_gain=s["new_vs_bilateral"]["ci99"][0]>0,
                         coarse_net=t["new_vs_bilateral"]["net"]>=0,
                         prior_bilateral_rescues=s["previous_bilateral_rescues"]==s["previous_rescues_kept"])
        else:
            tests.update(strict_over_curvature=s["new_vs_curvature"]["ci99"][0]>0,veto_wins=s["veto_wins_given_back"]==0)
        criteria[f]=tests
    linear=groups["linear_well"]["strict"]
    return criteria,dict(residual95=linear["remaining_before"]>0 and linear["residual95_margin"]["ci99"][0]>=0,
                         complete_residual=linear["remaining_before"]>0 and linear["still_missed"]==0)


def summarize(data,name,par):
    n,seed=design.PANELS[name]
    raw=data/(name+".bin")
    assert raw.stat().st_size==n//64*STRIDE and par["centers"]==n and par["seed"]==seed and sha(data/(name+".params"))==par["sha256"]
    records=np.memmap(raw,mode="r",dtype=np.uint8,shape=(n//64,STRIDE))
    legacy=records[:,:384].reshape(n,6)
    flags=np.unpackbits(records[:,384:432],axis=1,bitorder="little").reshape(n,6)
    groups={}
    audit={(n//64-1)*i//8 for i in range(9)}
    examples={}
    def endpoints(mask,cell,label):
        inds=np.flatnonzero(mask)
        if len(inds):
            lo,hi=int(inds[0]),int(inds[-1])
            audit.update((lo//64,hi//64));examples[f"{name}/{label}"]=[name,lo,cell]
    for i,family in enumerate(design.FAMILIES):
        cells=legacy[:,2*i:2*i+2].astype(np.uint16)|(flags[:,2*i:2*i+2].astype(np.uint16)<<8)
        key=cells[:,0].astype(np.int32)+(cells[:,1].astype(np.int32)<<9)
        counts=np.bincount(key,minlength=512**2)
        ids=np.flatnonzero(counts)
        pairs=np.column_stack((ids%512,ids//512))
        group=statistics(pairs,counts[ids],(0,1),n)
        group["widths"]={str(design.CELLS[2*i+j][1]):statistics(pairs,counts[ids],(j,),n) for j in (0,1)}
        groups[family]=group
        for j in (0,1):
            col=2*i+j
            prefix=f"{family}/{design.CELLS[col][1]}"
            scores=decode(cells[:,j])
            for target,level in (("strict",2),("coarse",1)):
                h=scores[-1]>=level
                for ref,k in (("bilateral",4),("curvature",2)):
                    other=scores[k]>=level
                    for event,mask in (("gain",h&~other),("loss",other&~h)):
                        endpoints(mask,col,f"{prefix}/{target}/{ref}/{event}")
            endpoints((flags[:,col]!=0)&(scores[0]==scores[1]),col,prefix+"/plateau_tie")
    primary,stretch=checks(groups)
    pay=n*6*256
    distinct=int(np.count_nonzero(legacy&16))
    return (dict(panel=name,seed=seed,centers=n,cases=6*n,groups=groups,criteria=primary,stretch=stretch,
                 passed=all(all(c.values()) for c in primary.values()),paid_per_solver=pay,six_logical_calls=6*pay,
                 distinct_final_offers=distinct,physical_fork_calls=pay+distinct,raw_sha256=sha(raw),
                 parameter_sha256=par["sha256"],selection_sha256=lock.SELECTION_SHA256),sorted(audit),examples)


def analyze(data):
    manifest=json.loads((data/"parameters.json").read_text())
    plan,examples={},{}
    for name in design.PANELS:
        result,plan[name],more=summarize(data,name,manifest["panels"][name])
        write_json(data/(name+".json"),result)
        examples.update(more)
        print(name,result["criteria"],result["stretch"],flush=True)
    write_json(data/"audit-groups.json",plan);write_json(data/"example-ids.json",examples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    analyze(p.parse_args().data)
