"""Check all cases, independently paired center moments, recovery fractions and rare-event bounds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
import math
from pathlib import Path

from experiments.affine_finish.common import sha, write_json
from experiments.budget_three_valleys.audit import binomial_cdf, verify_interval
from experiments.local_ripple import lock
from experiments.local_ripple.design import PANELS
from experiments.three_valleys.audit_counts import LOOKUP, NAMES
from experiments.three_valleys.design import cells


def panel(data,name):
    domain=name.split("-")[0]
    grid=cells(domain)
    n,seed=PANELS[name]
    roles=(*NAMES,"budget","local")
    m=len(grid)
    full=(1<<m)-1
    high=sum(1<<i for i,(_,_,b) in enumerate(grid) if b==512)
    low=full^high
    groups={"all":full,"256":low,"512":high}
    if domain=="familiar":
        groups["ripple_decoy/256"]=sum(1<<i for i,(f,_,b) in enumerate(grid) if f=="ripple_decoy" and b==256)
    elif domain=="affine":
        groups["cusp"]=sum(1<<i for i,(f,_,_) in enumerate(grid) if f=="cusp")
    moments={k:[[[0]*4 for _ in roles] for _ in range(2)] for k in groups}
    retention={}
    if domain=="familiar":
        retention={"256":("budget","three",90),"ripple_decoy/256":("budget","three",90)}
    elif domain=="affine":
        retention={"cusp":("parent","v",99)}
    else:
        retention={"all":("three","budget",99)}
    margins={k:[0,0] for k in retention}
    harm=[0,0]
    raw=data/(name+".bin")
    s=json.loads((data/(name+".json")).read_text())
    assert sha(raw)==s["raw_sha256"] and sha(data/(name+".params"))==s["parameters_sha256"]
    stride=3*m+32
    seen=distinct=checked=passed=changes=versus_three=0
    with raw.open("rb") as stream:
        while chunk:=stream.read(4096*stride):
            for offset in range(0,len(chunk),stride):
                packed=choose_mask=hg=gg=distinct_mask=0
                for j in range(m):
                    at=offset+3*j
                    flags=chunk[at]|chunk[at+1]<<8
                    code=flags&1023
                    valley_count=chunk[at+2]
                    t2,t4,v=code&3,code>>2&3,code>>4&3
                    h,g,d=bool(code&128),bool(code&256),bool(code&512)
                    local=bool(flags&1024)
                    inspected=bool(flags&8192)
                    atom=(flags>>11)&3
                    here=1<<j
                    assert max(t2,t4,v)<=2 and (d or v==(t4 if code&64 else t2))
                    assert g==(h or valley_count>=3) and flags<16384
                    assert inspected==(bool(low&here) and not h and g) and (inspected or atom==0)
                    assert atom<1<<len(lock.ATOMS) and local==(g if high&here else h or atom!=0)
                    packed|=LOOKUP[code]<<j
                    hg|=int(h)<<j
                    gg|=int(g)<<j
                    choose_mask|=int(local)<<j
                    distinct_mask|=int(d)<<j
                    checked+=inspected
                    passed+=atom!=0
                qmask=gg&high | hg&low
                assert not high&(choose_mask^qmask)
                changes+=((choose_mask^qmask)&distinct_mask).bit_count()
                versus_three+=((choose_mask^gg)&distinct_mask).bit_count()
                distinct+=distinct_mask.bit_count()
                seen+=1
                for k in range(2):
                    scores=[(packed>>(16*(6*k+j)))&full for j in range(6)]
                    g,h,p,v=scores[:4]
                    q=g&high | h&low
                    local=v&choose_mask | p&(full^choose_mask)
                    scores.extend((q,local))
                    harm[k]+=bool(low&q&~local)
                    for label,mask in groups.items():
                        for j,scores_arm in enumerate(scores):
                            saved=(mask&local&~scores_arm).bit_count()
                            lost=(mask&scores_arm&~local).bit_count()
                            count=moments[label][k][j]
                            count[0]+=(mask&scores_arm).bit_count()
                            count[1]+=saved
                            count[2]+=lost
                            count[3]+=(saved-lost)**2
                        if k==0 and label in retention:
                            ref,alt,percent=retention[label]
                            base=(mask&scores[roles.index(ref)]).bit_count()
                            comparator=(mask&scores[roles.index(alt)]).bit_count()-base
                            d=100*((mask&local).bit_count()-base)-percent*comparator
                            margins[label][0]+=d
                            margins[label][1]+=d*d
    assert seen==s["centers"]==n and s["seed"]==seed and s["selection_sha256"]==lock.SELECTION_SHA256
    all_group=s["groups"]["all"]
    assert (distinct,checked,passed,changes,versus_three)==tuple(all_group[k] for k in
           ("distinct_v_offers","local_features_checked","local_gate_passed","coordinate_changes_vs_budget","coordinate_changes_vs_three"))
    assert s["groups"]["512"]["coordinate_changes_vs_budget"]==0 and s["cases"]==n*m
    per_arm=n*sum(c[2] for c in grid)
    assert (s["per_arm_calls"],s["physical_fork_calls"],s["eight_arm_calls_without_sharing"])==(per_arm,per_arm+4*n*m+distinct,8*per_arm)
    lower,net={},{}
    for label,mask in groups.items():
        for k,level in enumerate(("strict","coarse")):
            report=s["groups"][label][level]
            for name_arm,(hits,won,lost,sq) in zip(roles,moments[label][k],strict=True):
                assert report["hits"][name_arm]==hits
                if name_arm=="local":
                    continue
                pair=report["against"][name_arm]
                assert (won,lost)==(pair["saved"],pair["lost"])
                net[label,level,name_arm]=won-lost
                lower[label,level,name_arm]=verify_interval(pair,n,mask.bit_count(),won-lost,sq)
        if label in retention:
            ref,alt,percent=retention[label]
            r=s["groups"][label]["strict"]["retention"]
            base=moments[label][0][roles.index(ref)][0]
            available=moments[label][0][roles.index(alt)][0]-base
            gained=moments[label][0][-1][0]-base
            assert (r["reference_gain"],r["candidate_gain"],r["percent_tested"])==(available,gained,percent)
            assert r["fraction"]==(gained/available if available>0 else None)
            margin=verify_interval(r,n,100*mask.bit_count(),*margins[label])
            lower[label,"retain"]=available>0 and margin>=0
    strong=None
    if domain=="smooth":
        tests=dict(strict_vs_three=lower["all","strict","three"]>0,retain_99pct_budget_advantage=lower["all","retain"])
        for k,level in enumerate(("strict","coarse")):
            r=s["smooth_256_harm"][level]
            upper=r["upper99"]
            assert (n,harm[k])==(r["centers"],r["centers_losing_any_width"])
            assert (upper==1. if harm[k]==n else math.isclose(binomial_cdf(harm[k],n,upper),.01,rel_tol=1e-8))
            tests[level+"_256_nonnegative_vs_budget"]=net["256",level,"budget"]>=0
            tests[level+"_256_harm_below_margin"]=upper<.0001
    else:
        tests=dict(coarse_net_vs_t2=net["all","coarse","t2"]>0,
                   coarse_vs_budget_within_margin=lower["all","coarse","budget"]>-.0001)
        if domain=="familiar":
            tests.update(strict_256_vs_budget=lower["256","strict","budget"]>0,
                         ripple_strict_256_vs_budget=lower["ripple_decoy/256","strict","budget"]>0,
                         strict_vs_height=lower["all","strict","height"]>0,
                         strict_vs_unconditional_v=lower["all","strict","v"]>0,strict_vs_native=lower["all","strict","parent"]>=0)
            strong=lower["256","retain"]
        else:
            tests.update(cusp_strict_vs_native=lower["cusp","strict","parent"]>0,
                         cusp_strict_vs_t4=lower["cusp","strict","t4"]>0,cusp_retains_99pct_v=lower["cusp","retain"],
                         strict_vs_t4=lower["all","strict","t4"]>0,coarse_vs_v_within_margin=lower["all","coarse","v"]>-.0001)
    assert tests==s["checks"] and all(tests.values())==s["primary_pass"] and strong==s["recovery90_pass"]
    return dict(centers=n,cases=n*m,physical_fork_calls=s["physical_fork_calls"],checks=tests,
                primary_pass=all(tests.values()),recovery90_pass=strong)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    data=p.parse_args().data
    with ProcessPoolExecutor(max_workers=len(PANELS)) as pool:
        reports=dict(zip(PANELS,pool.map(panel,repeat(data),PANELS),strict=True))
    write_json(data/"audit.json",reports)
