"""Independent stdlib recount from frequencies of complete center outcome patterns."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
import math
from pathlib import Path
import struct

from experiments.affine_finish.common import sha, write_json
from experiments.budget_three_valleys.audit import binomial_cdf, verify_interval
from experiments.three_valleys.design import cells
from experiments.veto_finish import design, lock

ROLES = ("t2","t4","parent","v","height","three","budget","curvature","veto")


def audit(data,name):
    n,seed=design.PANELS[name]
    domain=name.split("-")[0]
    grid=cells(domain)
    m=len(grid)
    low=sum(1<<j for j,(_,_,b) in enumerate(grid) if b==256)
    full=(1<<m)-1
    groups={"all":full,"256":low,"512":full^low}
    if domain=="familiar":
        groups["ripple_decoy/256"]=sum(1<<i for i,(f,_,b) in enumerate(grid) if f=="ripple_decoy" and b==256)
    if domain=="affine":
        groups["cusp"]=sum(1<<i for i,(f,_,_) in enumerate(grid) if f=="cusp")
    counter=Counter()
    stride=3*m+32
    raw=data/(name+".bin")
    with raw.open("rb") as f:
        while batch:=f.read(16384*stride):
            assert len(batch)%stride==0
            counter.update(batch[i:i+3*m] for i in range(0,len(batch),stride))
    assert sum(counter.values())==n
    totals=defaultdict(lambda:[0]*5)
    decision=defaultdict(lambda:[0]*3)
    margins=defaultdict(lambda:[0]*3)
    harm=Counter()
    for pattern,weight in counter.items():
        masks=[[0]*9 for _ in range(2)]
        eligible_mask=veto_mask=distinct_mask=0
        for j,(flags,count) in enumerate(struct.iter_unpack("<HB",pattern)):
            t2,t4,v=flags&3,(flags>>2)&3,(flags>>4)&3
            p=t4 if flags&64 else t2
            h,g,d,c,reopened,checked,veto=[bool(flags&(1<<b)) for b in (7,8,9,10,11,13,14)]
            high=grid[j][2]==512
            q=g if high else h
            assert max(t2,t4,v)<=2 and flags&36864==0 and (d or p==v)
            assert g==(h or count>=3) and checked==(not high and not h and g)
            assert (not reopened or checked) and c==(q or reopened)
            assert not veto or (reopened and d and not high)
            bit=1<<j
            if reopened and d: eligible_mask|=bit
            if d: distinct_mask|=bit
            if veto: veto_mask|=bit
            cs=(t2,t4,p,v,v if h else p,v if g else p,v if q else p,v if c else p,v if c and not veto else p)
            for k,t in enumerate((2,1)):
                for arm,value in enumerate(cs):
                    if value>=t: masks[k][arm]|=bit
        for group,mask in groups.items():
            for i,trial in enumerate((distinct_mask,eligible_mask,veto_mask)):
                decision[group][i]+=weight*(trial&mask).bit_count()
            for level,hits in zip(("strict","coarse"),masks):
                new=hits[8]&mask
                for j,ref in enumerate(ROLES):
                    other=hits[j]&mask
                    saved=(new&~other).bit_count()
                    lost=(other&~new).bit_count()
                    a=totals[group,level,ref]
                    a[0]+=weight*other.bit_count(); a[1]+=weight*saved; a[2]+=weight*lost
                    a[3]+=weight*(saved-lost)**2; a[4]+=weight*(saved!=lost)
                if group=="256":
                    harm[level]+=weight*bool(mask & hits[7] & ~new)
                if domain=="familiar" and level=="strict" and group in ("256","ripple_decoy/256"):
                    opportunity=(mask&hits[6]&~hits[7]).bit_count()
                    z=5*(new.bit_count()-(mask&hits[7]).bit_count())-opportunity
                    a=margins[group]; a[0]+=weight*opportunity; a[1]+=weight*z; a[2]+=weight*z*z
    s=json.loads((data/(name+".json")).read_text())
    assert (s["centers"],s["seed"],s["cases"],s["selection_sha256"])==(n,seed,n*m,lock.SELECTION_SHA256)
    assert s["parameters_sha256"]==sha(data/(name+".params")) and s["raw_sha256"]==sha(raw)
    assert s["physical_fork_calls"]==n*sum(b+4 for _,_,b in grid)+decision["all"][0]
    assert s["per_arm_calls"]==n*sum(b for _,_,b in grid) and s["nine_arm_calls_without_sharing"]==9*s["per_arm_calls"]
    checks={}; lower={}; net={}
    for group,mask in groups.items():
        g=s["groups"][group]
        assert decision[group]==[g["distinct_v"],g["reopened_distinct"],g["vetoed"]]
        for level in ("strict","coarse"):
            for ref in ROLES:
                hits,save,loss,sq,nz=totals[group,level,ref]
                assert g[level]["hits"][ref]==hits
                if ref=="veto": continue
                o=g[level]["against"][ref]
                assert (save,loss,nz)==(o["saved"],o["lost"],o["nonzero_centers"])
                net[group,level,ref]=save-loss
                lower[group,level,ref]=verify_interval(o,n,mask.bit_count(),save-loss,sq)
    assert decision["512"][-1]==0
    stronger=None
    if domain=="familiar":
        checks=dict(strict_256_vs_curvature=lower["256","strict","curvature"]>0,
                    ripple_strict_256_vs_curvature=lower["ripple_decoy/256","strict","curvature"]>0,
                    coarse_256_within_margin=lower["256","coarse","curvature"]>-.0001,
                    strict_vs_budget=lower["all","strict","budget"]>0,strict_vs_native=lower["all","strict","parent"]>0,
                    coarse_net_vs_t2=net["all","coarse","t2"]>0)
        for key,(opp,total,sq) in margins.items():
            row=s["groups"][key]["strict"]["net_recovery"]
            expected=net[key,"strict","curvature"]
            assert (opp,expected)==(row["opportunity"],row["net_gain"]) and row["fraction"]==(expected/opp if opp else None)
            bound=verify_interval(row,n,5*groups[key].bit_count(),total,sq)
            if key=="256": stronger=opp>0 and bound>=0
    else:
        for level in ("coarse","strict"):
            event=s["harm_256"][level]
            upper=event["upper99"]
            assert event["centers"]==n and harm[level]==event["centers_losing_any_width"]
            assert upper==1. if harm[level]==n else math.isclose(binomial_cdf(harm[level],n,upper),.01,rel_tol=1e-8)
            checks[level+"_256_nonnegative"]=net["256",level,"curvature"]>=0
            checks[level+"_256_harm_below_limit"]=upper<.0001
        if domain=="smooth": checks["strict_vs_three"]=lower["all","strict","three"]>0
        else:
            checks["cusp_strict_vs_native"]=lower["cusp","strict","parent"]>0
            checks["coarse_net_vs_t2"]=net["all","coarse","t2"]>0
    assert checks==s["checks"] and all(checks.values())==s["primary_pass"] and stronger==s["recovery20_pass"]
    return dict(centers=n,cases=n*m,distinct_center_patterns=len(counter),checks=checks,
                primary_pass=all(checks.values()),recovery20_pass=stronger)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        result=dict(zip(design.PANELS,pool.map(audit,repeat(args.data),design.PANELS),strict=True))
    write_json(args.data/"audit.json",result)
