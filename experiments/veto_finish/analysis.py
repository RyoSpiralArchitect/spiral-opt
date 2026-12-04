"""Count paired hits, clustered intervals and the registered fraction of C-only losses recovered."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.budget_three_valleys.analysis import audit_ids, upper_harm
from experiments.three_valleys.analysis import series, TARGETS
from experiments.three_valleys.design import cells
from experiments.veto_finish import design, lock

ROLES = ("t2","t4","parent","v","height","three","budget","curvature","veto")


def groups_for(grid):
    groups = defaultdict(list)
    for j,(family,width,budget) in enumerate(grid):
        for key in ("all", str(budget), family, f"{family}/{budget}", f"{family}/{width}/{budget}"):
            groups[key].append(j)
    return groups


def criteria(domain, groups, harm):
    def pair(key,level,ref):
        return groups[key][level]["against"][ref]
    if domain=="familiar":
        return dict(strict_256_vs_curvature=pair("256","strict","curvature")["ci99"][0]>0,
            ripple_strict_256_vs_curvature=pair("ripple_decoy/256","strict","curvature")["ci99"][0]>0,
            coarse_256_within_margin=pair("256","coarse","curvature")["ci99"][0]>-.0001,
            strict_vs_budget=pair("all","strict","budget")["ci99"][0]>0,
            strict_vs_native=pair("all","strict","parent")["ci99"][0]>0,
            coarse_net_vs_t2=pair("all","coarse","t2")["net"]>0)
    gates = {}
    for level,_ in TARGETS:
        gates[level+"_256_nonnegative"]=pair("256",level,"curvature")["net"]>=0
        gates[level+"_256_harm_below_limit"]=harm[level]["upper99"]<.0001
    if domain=="smooth":
        gates["strict_vs_three"]=pair("all","strict","three")["ci99"][0]>0
    else:
        gates["cusp_strict_vs_native"]=pair("cusp","strict","parent")["ci99"][0]>0
        gates["coarse_net_vs_t2"]=pair("all","coarse","t2")["net"]>0
    return gates


def analyze_panel(data,name,params):
    n,seed=design.PANELS[name]
    domain=name.split("-")[0]
    grid=cells(domain)
    m=len(grid)
    storage=data/(name+".bin")
    assert params==dict(centers=n,seed=seed,sha256=sha(data/(name+".params")))
    assert storage.stat().st_size==n*(3*m+32)
    records=np.memmap(storage,dtype=np.uint8,mode="r",shape=(n,3*m+32))
    octets=records[:,:3*m].reshape(n,m,3)
    flags=octets[:,:,0].astype(np.uint16) | (octets[:,:,1].astype(np.uint16)<<8)
    high=np.array([b==512 for _,_,b in grid])
    four,h,g,distinct,old,reopened,check,veto=[(flags & (1<<j))!=0 for j in (6,7,8,9,10,11,13,14)]
    eligible=reopened & distinct
    q=np.where(high,g,h)
    assert not np.any(flags & 36864)  # bits 12 and 15 are unused
    assert np.array_equal(g,h | (octets[:,:,2]>=3)) and np.array_equal(check,~high & ~h & g)
    assert not np.any(reopened & ~check) and np.array_equal(old,q|reopened)
    assert not np.any(veto & ~eligible) and not np.any(veto[:,high])
    scores={k:((flags>>(2*i))&3).astype(np.int8) for i,k in enumerate(("t2","t4","v"))}
    scores["parent"]=np.where(four,scores["t4"],scores["t2"])
    for role,vote in (("height",h),("three",g),("budget",q),("curvature",old),("veto",old & ~veto)):
        scores[role]=np.where(vote,scores["v"],scores["parent"])
    assert all(a.max()<=2 for a in scores.values()) and not np.any(~distinct & (scores["v"]!=scores["parent"]))
    ids={(n-1)*j//32 for j in range(33)}
    examples={}
    for j,(family,width,budget) in enumerate(grid):
        for level,threshold in TARGETS:
            hit=scores["veto"][:,j]>=threshold
            ctrl=scores["curvature"][:,j]>=threshold
            for event,mask in (("saved",hit & ~ctrl),("lost",ctrl & ~hit),("veto_tied",veto[:,j] & (hit==ctrl))):
                found=np.flatnonzero(mask)
                ids.update(audit_ids(found,6))
                if (found.size and domain=="familiar" and name.endswith("-a") and threshold==2
                        and event in ("saved","lost")):
                    key=family+"_"+event
                    examples[key]=min(examples.get(key,(n,m)),(int(found[0]),j))
    groups,harm={},{}
    for key,cols in groups_for(grid).items():
        width=len(cols)
        row=dict(cases=n*width, distinct_v=int(distinct[:,cols].sum()), reopened_distinct=int(eligible[:,cols].sum()),
                 vetoed=int(veto[:,cols].sum()))
        for level,threshold in TARGETS:
            hits={k:(a[:,cols]>=threshold).astype(np.int8) for k,a in scores.items()}
            summary=dict(hits={k:int(a.sum()) for k,a in hits.items()},against={})
            for ref in ROLES[:-1]:
                delta=hits["veto"]-hits[ref]
                summary["against"][ref]=dict(saved=int((delta>0).sum()),lost=int((delta<0).sum()),**series(delta,width))
            if key=="256" and domain in ("smooth","affine"):
                losses=int(np.any(hits["veto"]<hits["curvature"],axis=1).sum())
                harm[level]=dict(centers=n,centers_losing_any_width=losses,upper99=upper_harm(losses,n))
            if key in ("256","ripple_decoy/256") and level=="strict" and domain=="familiar":
                opportunity=(hits["budget"]>hits["curvature"]).astype(np.int8)
                gained=hits["veto"]-hits["curvature"]
                count=int(opportunity.sum())
                summary["net_recovery"]=dict(opportunity=count,net_gain=int(gained.sum()),
                    fraction=int(gained.sum())/count if count else None,percent_tested=20,
                    **series(5*gained-opportunity,width,5))
            row[level]=summary
        groups[key]=row
    gates=criteria(domain,groups,harm)
    recovery=None
    if domain=="familiar":
        z=groups["256"]["strict"]["net_recovery"]
        recovery=z["opportunity"]>0 and z["ci99"][0]>=0
    calls=n*sum(b for _,_,b in grid)
    result=dict(panel=name,seed=seed,centers=n,cases=n*m,per_arm_calls=calls,nine_arm_calls_without_sharing=9*calls,
                physical_fork_calls=calls+4*n*m+int(distinct.sum()),raw_sha256=sha(storage),parameters_sha256=params["sha256"],
                selection_sha256=lock.SELECTION_SHA256,groups=groups,harm_256=harm,checks=gates,
                primary_pass=all(gates.values()),recovery20_pass=recovery)
    return result,sorted(ids),{key:[name,*pair] for key,pair in examples.items()}


def analyze(data):
    params=json.loads((data/"parameters.json").read_text())
    assert params["selection_sha256"]==lock.SELECTION_SHA256
    ids,examples={},{}
    for name in design.PANELS:
        result,picked,events=analyze_panel(data,name,params["panels"][name])
        ids[name]=picked
        write_json(data/(name+".json"),result)
        examples.update(events)
        print(name,result["primary_pass"],result["recovery20_pass"],flush=True)
    write_json(data/"audit-blocks.json",ids)
    write_json(data/"example-ids.json",examples)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    analyze(parser.parse_args().data)
