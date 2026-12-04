"""Independently recount registered comparisons and route commitments from raw case bytes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
import math
from pathlib import Path
from statistics import NormalDist
import struct

from experiments.affine_finish.common import sha, write_json
from experiments.budget_three_valleys.design import PANELS
from experiments.three_valleys.audit_counts import LOOKUP, NAMES
from experiments.three_valleys.design import cells

Z = NormalDist().inv_cdf(.995)
LEVELS = ("strict", "coarse")


def verify_interval(row, n, width, net, square):
    assert (net,square)==(row["net"],row["sum_squared_center_differences"])
    mean = net/(n*width)
    err = Z*math.sqrt((square-net*net/n)/(n-1)/n)/width
    values = (mean,mean-err,mean+err)
    assert all(abs(x-y)<1e-14 for x,y in zip(values,(row["gain"],*row["ci99"]),strict=True))
    return values[1]


def binomial_cdf(k, n, p):
    # For an exact upper endpoint p is greater than k/n. Sum toward the small tail.
    if k==n:
        return 1.
    if k==0:
        return math.exp(n*math.log1p(-p))
    logmass=math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)+k*math.log(p)+(n-k)*math.log1p(-p)
    mass=math.exp(logmass)
    total=mass
    for j in range(k,0,-1):
        mass*=j/(n-j+1)*((1-p)/p)
        updated=total+mass
        if updated==total:
            break
        total=updated
    return total


def audit(data,name):
    s=json.loads((data/(name+".json")).read_text())
    n,seed=PANELS[name]
    domain=name.split("-")[0]
    grid=cells(domain)
    width=len(grid)
    all_cells=(1<<width)-1
    high=sum(1<<j for j,c in enumerate(grid) if c[2]==512)
    masks={"all":all_cells,"256":all_cells^high,"512":high}
    if domain=="affine":
        masks["cusp"]=sum(1<<j for j,c in enumerate(grid) if c[0]=="cusp")
    roles=(*NAMES,"budget")
    moments={group:[[[0]*4 for _ in roles] for _ in LEVELS] for group in masks}
    margins={group:[[0,0] for _ in LEVELS] for group in masks}
    harm=[0,0]
    raw=data/(name+".bin")
    assert sha(raw)==s["raw_sha256"]
    assert sha(data/(name+".params"))==s["parameters_sha256"]
    route=hashlib.sha256(b"spiral-opt/budget-three-valleys/routes/v1\0"+name.encode()+b"\0"+bytes.fromhex(s["parameters_sha256"]))
    seen=distinct=diff_h=diff_g=0
    step=3*width+32
    with raw.open("rb") as f:
        while batch:=f.read(4096*step):
            for pos in range(0,len(batch),step):
                packed=mask_h=mask_g=distinct_mask=0
                for j in range(width):
                    at=pos+3*j
                    code=batch[at] | batch[at+1]<<8
                    count=batch[at+2]
                    t2,t4,v=code&3,code>>2&3,code>>4&3
                    assert code<1024 and max(t2,t4,v)<=2
                    h,g,d=bool(code&128),bool(code&256),bool(code&512)
                    assert g==(h or count>=3) and (d or v==(t4 if code&64 else t2))
                    packed|=LOOKUP[code]<<j
                    mask_h|=int(h)<<j
                    mask_g|=int(g)<<j
                    distinct_mask|=int(d)<<j
                selected=(mask_g&high)|(mask_h&(all_cells^high))
                route.update(batch[pos+3*width:pos+step]+struct.pack("<H",selected))
                seen+=1
                distinct+=distinct_mask.bit_count()
                diff_h+=(distinct_mask&(selected^mask_h)).bit_count()
                diff_g+=(distinct_mask&(selected^mask_g)).bit_count()
                for level in range(2):
                    scores=[(packed>>(16*(level*6+j)))&all_cells for j in range(6)]
                    g,h,p,v=scores[:4]
                    q=(high&g)|((all_cells^high)&h)
                    scores.append(q)
                    harm[level]+=bool(high&h&~q)
                    for group,mask in masks.items():
                        for j,hit in enumerate(scores):
                            saved=(mask&q&~hit).bit_count()
                            lost=(mask&hit&~q).bit_count()
                            r=moments[group][level][j]
                            r[0]+=(mask&hit).bit_count()
                            r[1]+=saved
                            r[2]+=lost
                            r[3]+=(saved-lost)**2
                        delta=100*(mask&q).bit_count()-(mask&p).bit_count()-99*(mask&v).bit_count()
                        pair=margins[group][level]
                        pair[0]+=delta
                        pair[1]+=delta*delta

    assert seen==s["centers"]==n and seed==s["seed"] and n*width==s["cases"]
    assert route.hexdigest()==s["routes_sha256"]
    all_group=s["groups"]["all"]
    assert (distinct,diff_h,diff_g)==tuple(all_group[k] for k in
           ("distinct_v_offers","budget_coordinate_differs_from_height","budget_coordinate_differs_from_three"))
    assert s["groups"]["256"]["budget_coordinate_differs_from_height"]==0
    assert s["groups"]["512"]["budget_coordinate_differs_from_three"]==0
    pay=n*sum(c[2] for c in grid)
    assert (s["per_arm_calls"],s["physical_fork_calls"],s["seven_arm_calls_without_sharing"])==(pay,pay+4*n*width+distinct,7*pay)
    lower={}
    net={}
    for group,mask in masks.items():
        for level,key in enumerate(LEVELS):
            report=s["groups"][group][key]
            for role,(hits,saved,lost,square) in zip(roles,moments[group][level],strict=True):
                assert hits==report["hits"][role]
                if role=="budget":
                    continue
                row=report["against"][role]
                assert (saved,lost)==(row["saved"],row["lost"])
                net[group,key,role]=saved-lost
                lower[group,key,role]=verify_interval(row,n,mask.bit_count(),saved-lost,square)
            lower[group,key,"retain"]=verify_interval(report["retention"],n,100*mask.bit_count(),*margins[group][level])
    if domain=="smooth":
        tests={"strict_improves_over_all_budget_three": lower["all","strict","three"]>0}
        for level,key in enumerate(LEVELS):
            h=s["smooth_512_harm"][key]
            k=harm[level]
            assert (k,n)==(h["centers_losing_any_width"],h["centers"])
            upper=h["upper99"]
            if k==n:
                assert upper==1.
            else:
                assert k/n<upper<1 and math.isclose(binomial_cdf(k,n,upper),.01,rel_tol=1e-8)
            tests[key+"_512_harm_upper_below_margin"]=upper<.0001
            tests[key+"_512_net_vs_height_nonnegative"]=net["512",key,"height"]>=0
    else:
        tests=dict(coarse_net_vs_t2_positive=net["all","coarse","t2"]>0,
                   coarse_vs_height_within_margin=lower["all","coarse","height"]>-.0001)
        if domain=="familiar":
            tests.update(strict_vs_height_positive=lower["all","strict","height"]>0,
                         strict_512_vs_height_positive=lower["512","strict","height"]>0,
                         strict_vs_v_positive=lower["all","strict","v"]>0,
                         strict_vs_parent_nonnegative=lower["all","strict","parent"]>=0,
                         coarse_vs_parent_within_margin=lower["all","coarse","parent"]>-.0001)
        else:
            tests.update(cusp_strict_vs_parent_positive=lower["cusp","strict","parent"]>0,
                         cusp_strict_vs_t4_positive=lower["cusp","strict","t4"]>0,
                         cusp_retains_99pct_v=lower["cusp","strict","retain"]>=0,
                         strict_vs_t4_positive=lower["all","strict","t4"]>0,
                         coarse_vs_v_within_margin=lower["all","coarse","v"]>-.0001)
    assert tests==s["checks"] and all(tests.values())==s["passed"]
    return dict(centers=n,cases=n*width,physical_fork_calls=s["physical_fork_calls"],
                route_sha256=route.hexdigest(),checks=tests,passed=all(tests.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=len(PANELS)) as pool:
        audited=dict(zip(PANELS,pool.map(audit,repeat(args.data),PANELS),strict=True))
    write_json(args.data/"audit.json",audited)
