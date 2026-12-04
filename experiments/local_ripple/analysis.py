"""Recompute eight paired outcomes, recovery margins and center-level harm from all raw codes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.affine_finish.common import sha, write_json
from experiments.budget_three_valleys.analysis import audit_ids, upper_harm
from experiments.three_valleys.analysis import series, TARGETS
from experiments.three_valleys.design import cells
from experiments.local_ripple import lock
from experiments.local_ripple.design import PANELS, ROLES


def efficiency(hit, ref, alternative, width, retain):
    candidate_gain=hit["local"].astype(np.int16)-hit[ref]
    reference_gain=hit[alternative].astype(np.int16)-hit[ref]
    margin=series(100*candidate_gain-retain*reference_gain,width,100)
    opportunity=int(reference_gain.sum())
    net=int(candidate_gain.sum())
    return dict(**margin,reference_gain=opportunity,candidate_gain=net,
                fraction=net/opportunity if opportunity>0 else None,percent_tested=retain)


def checks(domain,groups,harm):
    def lower(group,level,ref):
        return groups[group][level]["against"][ref]["ci99"][0]
    def margin(group):
        d=groups[group]["strict"]["retention"]
        return d["reference_gain"]>0 and d["ci99"][0]>=0
    if domain=="smooth":
        out=dict(strict_vs_three=lower("all","strict","three")>0,
                 retain_99pct_budget_advantage=margin("all"))
        for level,_ in TARGETS:
            out[level+"_256_nonnegative_vs_budget"]=groups["256"][level]["against"]["budget"]["net"]>=0
            out[level+"_256_harm_below_margin"]=harm[level]["upper99"]<.0001
        return out
    out=dict(coarse_net_vs_t2=groups["all"]["coarse"]["against"]["t2"]["net"]>0,
             coarse_vs_budget_within_margin=lower("all","coarse","budget")>-.0001)
    if domain=="familiar":
        out.update(strict_256_vs_budget=lower("256","strict","budget")>0,
                   ripple_strict_256_vs_budget=lower("ripple_decoy/256","strict","budget")>0,
                   strict_vs_height=lower("all","strict","height")>0,
                   strict_vs_unconditional_v=lower("all","strict","v")>0,
                   strict_vs_native=lower("all","strict","parent")>=0)
    else:
        out.update(cusp_strict_vs_native=lower("cusp","strict","parent")>0,
                   cusp_strict_vs_t4=lower("cusp","strict","t4")>0,
                   cusp_retains_99pct_v=margin("cusp"),strict_vs_t4=lower("all","strict","t4")>0,
                   coarse_vs_v_within_margin=lower("all","coarse","v")>-.0001)
    return out


def summarize(data,name,registered):
    domain=name.split("-")[0]
    n,seed=PANELS[name]
    grid=cells(domain)
    m=len(grid)
    raw=data/(name+".bin")
    if (raw.stat().st_size!=n*(3*m+32) or sha(data/(name+".params"))!=registered["sha256"]
            or (n,seed)!=(registered["centers"],registered["seed"])):
        raise ValueError("incomplete panel or wrong parameters")
    records=np.memmap(raw,dtype=np.uint8,mode="r",shape=(n,3*m+32))
    rows=records[:,:3*m].reshape(n,m,3)
    flags=rows[:,:,0].astype(np.uint16) | (rows[:,:,1].astype(np.uint16)<<8)
    high=np.array([b==512 for _,_,b in grid])
    four,h,g,distinct,local,checked=((flags&(1<<i))!=0 for i in (6,7,8,9,10,13))
    mask=(flags>>11)&3
    q=np.where(high,g,h)
    if (np.any(flags>>14) or np.any(mask>=1<<len(lock.ATOMS)) or np.any(g!=(h | (rows[:,:,2]>=3)))
            or np.any(checked!=(~high & ~h & g)) or np.any((~checked)&(mask!=0))
            or np.any(local!=(q | (mask!=0)))):
        raise ValueError("invalid decision code")
    scores={k:((flags>>(2*i))&3).astype(np.int8) for i,k in enumerate(("t2","t4","v"))}
    scores["parent"]=np.where(four,scores["t4"],scores["t2"])
    for k,vote in (("height",h),("three",g),("budget",q),("local",local)):
        scores[k]=np.where(vote,scores["v"],scores["parent"])
    if any(np.any(a>2) for a in scores.values()) or np.any(~distinct & (scores["parent"]!=scores["v"])):
        raise ValueError("invalid endpoint scores")
    allowed=distinct & (local!=q)
    kept=distinct & (local!=g)
    columns=defaultdict(list)
    ids={(n-1)*i//32 for i in range(33)}
    examples={}
    for j,(family,width,budget) in enumerate(grid):
        for key in ("all",family,str(width),str(budget),f"{family}/{budget}",f"{family}/{width}/{budget}"):
            columns[key].append(j)
        for change in (allowed[:,j],kept[:,j] & checked[:,j]):
            ids.update(audit_ids(np.flatnonzero(change),3))
        for level,threshold in TARGETS:
            hit=scores["local"][:,j]>=threshold
            for ref in ("budget","three","height"):
                ctrl=scores[ref][:,j]>=threshold
                for direction,arr in (("saved",hit & ~ctrl),("lost",ctrl & ~hit)):
                    hits=np.flatnonzero(arr)
                    ids.update(audit_ids(hits,8))
                    if (hits.size and name.endswith("-a") and budget==256 and threshold==2 and
                            ((family=="ripple_decoy" and ref=="budget") or (domain=="smooth" and ref in ("budget","three")))):
                        label=family+"_"+direction+"_vs_"+ref
                        examples[label]=min(examples.get(label,(n,m)),(int(hits[0]),j))
    groups={}
    harm={}
    for key,cols in columns.items():
        width=len(cols)
        group=dict(cases=n*width,distinct_v_offers=int(distinct[:,cols].sum()),
                   local_features_checked=int(checked[:,cols].sum()),local_gate_passed=int((mask[:,cols]!=0).sum()),
                   coordinate_changes_vs_budget=int(allowed[:,cols].sum()),coordinate_changes_vs_three=int(kept[:,cols].sum()))
        for level,threshold in TARGETS:
            hit={k:(scores[k][:,cols]>=threshold).astype(np.int8) for k in ROLES}
            summary=dict(hits={k:int(v.sum()) for k,v in hit.items()},against={})
            for ref in ROLES[:-1]:
                diff=hit["local"]-hit[ref]
                summary["against"][ref]=dict(saved=int((diff>0).sum()),lost=int((diff<0).sum()),**series(diff,width))
                if domain=="smooth" and key=="256" and ref=="budget":
                    losses=int(np.any(diff<0,axis=1).sum())
                    harm[level]=dict(centers=n,centers_losing_any_width=losses,upper99=upper_harm(losses,n))
            if level=="strict":
                if domain=="familiar" and key in ("256","ripple_decoy/256"):
                    summary["retention"]=efficiency(hit,"budget","three",width,90)
                if domain=="smooth" and key=="all":
                    summary["retention"]=efficiency(hit,"three","budget",width,99)
                if domain=="affine" and key=="cusp":
                    summary["retention"]=efficiency(hit,"parent","v",width,99)
            group[level]=summary
        groups[key]=group
    if groups["512"]["coordinate_changes_vs_budget"]:
        raise ValueError("512 history differs from Q")
    primary=checks(domain,groups,harm)
    strong=None
    if domain=="familiar":
        margin=groups["256"]["strict"]["retention"]
        strong=margin["reference_gain"]>0 and margin["ci99"][0]>=0
    per_arm=n*sum(c[2] for c in grid)
    summary=dict(panel=name,seed=seed,centers=n,cases=n*m,selection_sha256=lock.SELECTION_SHA256,
                 per_arm_calls=per_arm,eight_arm_calls_without_sharing=8*per_arm,
                 physical_fork_calls=per_arm+4*n*m+groups["all"]["distinct_v_offers"],
                 parameters_sha256=registered["sha256"],raw_sha256=sha(raw),groups=groups,
                 smooth_256_harm=harm,checks=primary,primary_pass=all(primary.values()),recovery90_pass=strong)
    return summary,sorted(ids),{key:[name,*v] for key,v in examples.items()}


def analyze(data):
    params=json.loads((data/"parameters.json").read_text())
    if params["selection_sha256"]!=lock.SELECTION_SHA256:
        raise ValueError("incorrect registered selection")
    ids,examples={},{}
    for name in PANELS:
        summary,ids[name],events=summarize(data,name,params["panels"][name])
        write_json(data/(name+".json"),summary)
        examples.update(events)
        print(name,summary["cases"],flush=True)
    write_json(data/"audit-blocks.json",ids)
    write_json(data/"example-ids.json",examples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    analyze(p.parse_args().data)
