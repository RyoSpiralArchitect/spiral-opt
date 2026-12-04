"""Score the two registered replications separately, pairing both widths within each center."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.bilateral_finish import design, lock
from experiments.three_valleys.analysis import series, TARGETS

STRIDE=416


def statistics(scores,cols,family):
    width=len(cols)
    result={}
    for target,level in TARGETS:
        hits={k:(v[:,cols]>=level).astype(np.int8) for k,v in scores.items()}
        c,j,r=(hits[k] for k in ("curvature","veto","bilateral"))
        opportunity=(c>j)
        old_win=(j>c)
        def compare(a,b):
            delta=a-b
            return dict(saved=int((delta>0).sum()),lost=int((delta<0).sum()),**series(delta,width))
        change=compare(r,j)
        vs_c=compare(r,c)
        previously=compare(j,c)
        linear=family=="linear_well"
        opportunity_count=int(opportunity.sum())
        prior_win_count=int(old_win.sum())
        new_net=(r-j) if linear else (r-c)
        reference=opportunity if linear else (j-c)
        margin=100*new_net.astype(np.int16)-95*reference.astype(np.int16)
        denominator=int(reference.sum())
        old_lost=int((old_win & (r==0)).sum())
        missed=int((opportunity & (r==0)).sum())
        result[target]=dict(hits={k:int(h.sum()) for k,h in hits.items()},new_vs_veto=change,new_vs_curvature=vs_c,
                  veto_vs_curvature=previously,curvature_only=opportunity_count,rescued=opportunity_count-missed,
                  missed=missed,veto_only=prior_win_count,retained=prior_win_count-old_lost,given_back=old_lost,
                  margin95=series(margin,width,100),net_fraction=(float(new_net.sum()/denominator) if denominator>0 else None))
    return result


def gates(groups):
    ordinary,literal={},{}
    for f in design.FAMILIES:
        strict=groups[f]["strict"]
        coarse=groups[f]["coarse"]
        if f=="linear_well":
            checks=dict(positive_opportunities=strict["curvature_only"]>0,strict_gain=strict["new_vs_veto"]["ci99"][0]>0,
                        recover95=strict["margin95"]["ci99"][0]>=0,coarse_net=coarse["new_vs_veto"]["net"]>=0)
            literal[f]=strict["missed"]==0 and strict["new_vs_veto"]["lost"]==0
        else:
            checks=dict(positive_previous_uplift=strict["veto_vs_curvature"]["net"]>0,
                        strict_gain=strict["new_vs_curvature"]["ci99"][0]>0,
                        retain95=strict["margin95"]["ci99"][0]>=0,coarse_net=coarse["new_vs_curvature"]["net"]>0)
            literal[f]=strict["given_back"]==0
        ordinary[f]=checks
    return ordinary,literal


def summarize(data,name,params):
    n,seed=design.PANELS[name]
    m=len(design.CELLS)
    raw=data/(name+".bin")
    if (raw.stat().st_size!=n//64*STRIDE or params["centers"]!=n or params["seed"]!=seed or
            sha(data/(name+".params"))!=params["sha256"]):
        raise ValueError("incomplete table or different inputs")
    records=np.memmap(raw,mode="r",dtype=np.uint8,shape=(n//64,STRIDE))
    codes=records[:,:384].reshape(n,m)
    parent=codes&3
    v=(codes>>2)&3
    distinct=(codes&16)!=0
    c=(codes&32)!=0
    veto=(codes&64)!=0
    keep=(codes&128)!=0
    if (np.any(parent>2) or np.any(v>2) or np.any(~distinct&(parent!=v)) or np.any(veto&(~c|~distinct))
            or np.any(keep&~veto)):
        raise ValueError("invalid branch or threshold")
    scores=dict(native=parent,v=v,curvature=np.where(c,v,parent),veto=np.where(c&~veto,v,parent),
                bilateral=np.where(c&(~veto|keep),v,parent))
    groups={}
    replay=set((n//64-1)*i//8 for i in range(9))
    examples={}
    def select(label,mask,col):
        ids=np.flatnonzero(mask)
        if len(ids):
            first,last=map(int,(ids[0],ids[-1]))
            replay.update((first//64,last//64))
            examples[name+"/"+label]=[name,first,col]
    for i,f in enumerate(design.FAMILIES):
        both=slice(2*i,2*i+2)
        groups[f]=statistics(scores,range(2*i,2*i+2),f)
        groups[f].update(cases=2*n,vetoed=int(veto[:,both].sum()),protected=int(keep[:,both].sum()))
        widths={}
        for col in range(2*i,2*i+2):
            width=design.CELLS[col][1]
            widths[str(width)]=statistics(scores,[col],f)
            for label,level in TARGETS:
                outcome=scores["bilateral"][:,col]>=level
                for ref in ("veto","curvature"):
                    other=scores[ref][:,col]>=level
                    for direction,mask in (("gain",outcome&~other),("loss",other&~outcome)):
                        select(f"{f}/{width}/{label}/{ref}/{direction}",mask,col)
            select(f"{f}/{width}/protected_tie",keep[:,col]&(parent[:,col]==v[:,col]),col)
            # A missed C-only linear case has tied outcomes against J but changed outcomes against C.
        groups[f]["widths"]=widths
    checks,literal=gates(groups)
    per_arm=n*m*256
    return (dict(panel=name,seed=seed,centers=n,cases=n*m,groups=groups,checks=checks,literal=literal,
                 passed=all(all(v.values()) for v in checks.values()),literal_passed=all(literal.values()),
                 paid_per_arm=per_arm,five_arms_without_sharing=5*per_arm,
                 distinct_final_offers=int(distinct.sum()),physical_fork_calls=per_arm+int(distinct.sum()),
                 parameters_sha256=params["sha256"],raw_sha256=sha(raw),selection_sha256=lock.SELECTION_SHA256),
            sorted(replay),examples)


def analyze(data):
    parameters=json.loads((data/"parameters.json").read_text())
    groups,examples={},{}
    for name in design.PANELS:
        result,groups[name],cases=summarize(data,name,parameters["panels"][name])
        write_json(data/(name+".json"),result)
        examples.update(cases)
        print(name,result["checks"],flush=True)
    write_json(data/"audit-groups.json",groups)
    write_json(data/"example-ids.json",examples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    analyze(p.parse_args().data)
