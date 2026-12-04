"""Recount paired endpoints and recompute the registered intervals using integer bitsets."""
import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

from experiments.affine_finish.common import sha, write_json
from experiments.three_valleys.design import cells, PANELS

NAMES = ("three","height","parent","v","t2","t4")
Z = NormalDist().inv_cdf(.995)


def bits(code):
    t2=code&3
    t4=code>>2&3
    v=code>>4&3
    p=t4 if code&64 else t2
    h=v if code&128 else p
    g=v if code&256 else p
    output=0
    for j,score in enumerate((g,h,p,v,t2,t4)):
        for k,level in enumerate((2,1)):
            if score>=level:
                output |= 1<<(16*(6*k+j))
    return output


LOOKUP=tuple(bits(i) for i in range(1024))


def audit(data, name):
    published=json.loads((data/(name+".json")).read_text())
    grid=cells(name.split("-")[0])
    n,seed=PANELS[name]
    m=len(grid)
    selected={"all":(1<<m)-1}
    if name.startswith("affine"):
        selected["cusp"]=sum(1<<i for i,c in enumerate(grid) if c[0]=="cusp")
    accum={group:[[[0]*4 for role in NAMES] for level in range(2)] for group in selected}
    retention={group:[[0,0],[0,0]] for group in selected}
    family_counts={}
    for family,_,_ in grid:
        mask=sum(1<<i for i,c in enumerate(grid) if c[0]==family)
        family_counts[family]=(mask,[[0,0],[0,0]])
    total=switched=distinct=0
    raw=data/(name+".bin")
    if sha(raw)!=published["raw_sha256"]:
        raise ValueError("raw table hash")
    with raw.open("rb") as f:
        stride=3*m+32
        while batch:=f.read(4096*stride):
            for row in range(0,len(batch),stride):
                packed=0
                for j in range(m):
                    off=row+3*j
                    code=batch[off] | batch[off+1]<<8
                    count=batch[off+2]
                    t2,t4,v=(code&3,code>>2&3,code>>4&3)
                    assert max(t2,t4,v)<=2 and code<1024
                    use4,h,g,d=(bool(code&(1<<bit)) for bit in (6,7,8,9))
                    assert g==(h or count>=3) and (d or v==(t4 if use4 else t2))
                    packed |= LOOKUP[code]<<j
                    distinct+=d
                    switched+=g and not h and d
                total+=1
                for k in range(2):
                    scores=[(packed>>(16*(6*k+i)))&((1<<m)-1) for i in range(6)]
                    g,h,p,v=scores[:4]
                    for family,(mask,counts) in family_counts.items():
                        counts[k][0]+=(mask&g&~h).bit_count()
                        counts[k][1]+=(mask&h&~g).bit_count()
                    for group,mask in selected.items():
                        for arm,score in enumerate(scores):
                            won=(mask&g&~score).bit_count()
                            lost=(mask&score&~g).bit_count()
                            rec=accum[group][k][arm]
                            rec[0]+=(mask&score).bit_count()
                            rec[1]+=won
                            rec[2]+=lost
                            rec[3]+=(won-lost)**2
                        moment=100*(mask&g).bit_count()-(mask&p).bit_count()-99*(mask&v).bit_count()
                        rec=retention[group][k]
                        rec[0]+=moment
                        rec[1]+=moment*moment
    assert total==n and seed==published["seed"] and n*m==published["cases"]
    all_group=published["groups"]["all"]
    assert distinct==all_group["distinct_v_offers"] and switched==all_group["additional_distinct_v_calls"]
    pay=n*sum(cell[2] for cell in grid)
    assert published["physical_fork_calls"]==pay+4*n*m+distinct and published["six_arm_calls_without_sharing"]==6*pay
    low={}
    def check(pair,net,square,width):
        mean=net/n/width
        se=math.sqrt((square-net*net/n)/(n-1)/n)/width
        interval=[mean-Z*se,mean+Z*se]
        assert pair["net"]==net and pair["sum_squared_center_differences"]==square
        assert all(abs(x-y)<1e-14 for x,y in zip(interval,pair["ci99"],strict=True))
        return interval[0]
    for k,level in enumerate(("strict","coarse")):
        for family,(_,counts) in family_counts.items():
            reported=published["groups"][family][level]["against"]["height"]
            assert counts[k]==[reported["saved"],reported["lost"]]
        for group,mask in selected.items():
            reported=published["groups"][group][level]
            for j,(hit,won,lost,square) in enumerate(accum[group][k]):
                arm=NAMES[j]
                assert hit==reported["hits"][arm]
                if arm!="three":
                    pair=reported["against"][arm]
                    assert (won,lost)==(pair["saved"],pair["lost"])
                    low[group,level,arm]=check(pair,won-lost,square,mask.bit_count())
            low[group,level,"retain"]=check(reported["retention"],*retention[group][k],100*mask.bit_count())
    lo=lambda target,arm:low["all",target,arm]
    criteria={}
    if name.startswith("smooth"):
        criteria["smooth_strict_vs_height"]=lo("strict","height")>0
    else:
        c=accum["all"][1][NAMES.index("t2")]
        criteria.update(coarse_net_vs_t2=c[1]>c[2],coarse_vs_height=lo("coarse","height")>-.0001)
        if name.startswith("familiar"):
            criteria.update(strict_vs_height=lo("strict","height")>0,strict_vs_parent=lo("strict","parent")>=0,
                            strict_vs_v=lo("strict","v")>0,coarse_vs_parent=lo("coarse","parent")>-.0001)
        else:
            criteria.update(cusp_strict_vs_parent=low["cusp","strict","parent"]>0,
                            cusp_strict_vs_t4=low["cusp","strict","t4"]>0,cusp_retains_99pct_v=low["cusp","strict","retain"]>=0,
                            strict_vs_t4=lo("strict","t4")>0,coarse_vs_v=lo("coarse","v")>-.0001)
    assert published["checks"]==criteria and published["passed"]==all(criteria.values())
    return dict(centers=total,cases=n*m,physical_fork_calls=published["physical_fork_calls"],checks=criteria)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--write",type=Path,required=True)
    args=p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat
    with ProcessPoolExecutor(max_workers=len(PANELS)) as pool:
        result=dict(zip(PANELS,pool.map(audit,repeat(args.data),PANELS),strict=True))
    write_json(args.write,result)
