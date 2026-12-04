"""Verify all case totals, center-level moments and replay choices using the standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from collections import Counter
from experiments.affine_finish.common import sha,write_json
from experiments.budget_three_valleys.audit import verify_interval
from experiments.plateau_finish import design,lock


def scores(b):
    p,v=b%4,b//4%4
    distinct,choose,veto,prior,new=(bool(b&(1<<k)) for k in range(4,9))
    assert max(p,v)<=2 and (distinct or p==v) and (not veto or choose and distinct)
    assert (not prior or veto) and (not new or veto and not prior)
    return (p,v,v if choose else p,p if veto or not choose else v,v if prior or choose and not veto else p,
            v if (prior or new or choose and not veto) else p)


def check_rows(table,columns,stats,n):
    width=len(columns)
    assert stats["cases"]==n*width
    for key,bit in (("plateau_protected",256),("bilateral_protected",128)):
        assert stats[key]==sum(mult*sum(bool(cells[i]&bit) for i in columns) for cells,mult in table.items())
    for key,level in (("strict",2),("coarse",1)):
        row=stats[key]
        counts=Counter()
        hits=[0]*6
        saved=[0]*4
        lost=[0]*4
        squares=[0]*5
        nonzero=[0]*5
        margin=0
        for codes,mult in table.items():
            delta=[0]*5
            for i in columns:
                sign=[int(x>=level) for x in scores(codes[i])]
                for k,h in enumerate(sign): hits[k]+=mult*h
                c,j,r,z=sign[2:]
                for k,e in enumerate((z-r,z-c,r-j,j-c)):
                    saved[k]+=mult*(e>0)
                    lost[k]+=mult*(e<0)
                    delta[k]+=e
                orig=c and not j
                rem=c and not r
                earlier=orig and r
                win=j and not c
                for attr,h in (("remaining_before",rem),("additional_recovered",rem and z),("still_missed",rem and not z),
                    ("original_veto_losses",orig),("previous_bilateral_rescues",earlier),("previous_rescues_kept",earlier and z),
                    ("cumulative_recovered",orig and z),("original_veto_wins",win),("original_veto_wins_kept",win and z),
                    ("veto_wins_given_back",win and not z)):
                    counts[attr]+=mult*h
                delta[4]+=100*(z-r)-95*int(rem)
            for k,d in enumerate(delta):
                squares[k]+=mult*d*d
                nonzero[k]+=mult*(d!=0)
            margin+=mult*delta[4]
        assert [row["hits"][k] for k in design.ROLES]==hits
        for attr,value in counts.items(): assert row[attr]==value,attr
        for k,attr in enumerate(("new_vs_bilateral","new_vs_curvature","bilateral_vs_veto","prior_veto_vs_curvature")):
            stat=row[attr]
            assert (stat["saved"],stat["lost"],stat["nonzero_centers"])==(saved[k],lost[k],nonzero[k])
            verify_interval(stat,n,width,saved[k]-lost[k],squares[k])
        assert row["residual95_margin"]["nonzero_centers"]==nonzero[4]
        verify_interval(row["residual95_margin"],n,width*100,margin,squares[4])
        for q,num,den in (("additional_recovery_fraction","additional_recovered","remaining_before"),
                           ("cumulative_fraction","cumulative_recovered","original_veto_losses")):
            assert row[q]==(counts[num]/counts[den] if counts[den] else None)


def audit(data,name,groups,examples):
    s=json.loads((data/(name+".json")).read_text())
    manifest=json.loads((data/"parameters.json").read_text())
    n,seed=design.PANELS[name]
    assert (n,seed,6*n,lock.SELECTION_SHA256)==(s["centers"],s["seed"],s["cases"],s["selection_sha256"])
    assert sha(data/(name+".params"))==manifest["panels"][name]["sha256"]==s["parameter_sha256"]
    patterns={}
    raw=hashlib.sha256()
    group_hash=hashlib.sha256()
    index=0
    with (data/(name+".bin")).open("rb") as f:
        while chunk:=f.read(464*2048):
            assert len(chunk)%464==0
            raw.update(chunk)
            for at in range(0,len(chunk),464):
                bitset=int.from_bytes(chunk[at+384:at+432],"little")
                group_hash.update(chunk[at+432:at+464])
                for low,high in struct.iter_unpack("<IH",chunk[at:at+384]):
                    signature=((low|(high<<32))<<6)|(bitset&63)
                    bitset>>=6
                    item=patterns.get(signature)
                    if item is None: patterns[signature]=[1,index,index]
                    else: item[0]+=1;item[2]=index
                    index+=1
                assert not bitset
    assert index==n and raw.hexdigest()==s["raw_sha256"]
    tables=[Counter(),Counter(),Counter()]
    bounds={}
    distinct=0
    for signature,(freq,first,last) in patterns.items():
        mask=signature&63
        body=signature>>6
        codes=[((body>>(8*i))&255)|(((mask>>i)&1)<<8) for i in range(6)]
        for j,b in enumerate(codes):
            p,v,c,_,r,z=scores(b)
            distinct+=freq*bool(b&16)
            family,width,_=design.CELLS[j]
            conditions=[]
            for level,label in ((1,"coarse"),(2,"strict")):
                for ref,score in (("bilateral",r),("curvature",c)):
                    if (z>=level)!=(score>=level):
                        conditions.append(f"{label}/{ref}/"+("gain" if z>=level else "loss"))
            if b&256 and p==v: conditions.append("plateau_tie")
            for event in conditions:
                key=f"{name}/{family}/{width}/{event}"
                a,h,_=bounds.get(key,(n,-1,j))
                bounds[key]=(min(a,first),max(h,last),j)
        for i,t in enumerate(tables): t[tuple(codes[2*i:2*i+2])]+=freq
    ids={(n//64-1)*i//8 for i in range(9)}
    wanted={}
    for key,(a,h,j) in bounds.items():
        wanted[key]=[name,a,j];ids.update((a//64,h//64))
    assert sorted(ids)==groups and wanted==examples
    criteria={}
    for f,table in zip(design.FAMILIES,tables,strict=True):
        g=s["groups"][f]
        assert sum(table.values())==n
        check_rows(table,(0,1),g,n)
        for i,w in enumerate((.015,.06)): check_rows(table,(i,),g["widths"][str(w)],n)
        strict,coarse=g["strict"],g["coarse"]
        crit={"all_incumbent_strict":strict["new_vs_bilateral"]["lost"]==0,"all_incumbent_coarse":coarse["new_vs_bilateral"]["lost"]==0}
        if f=="linear_well":
            crit.update(positive_residual=strict["remaining_before"]>0,strict_gain=strict["new_vs_bilateral"]["ci99"][0]>0,
                        coarse_net=coarse["new_vs_bilateral"]["net"]>=0,prior_bilateral_rescues=strict["previous_bilateral_rescues"]==strict["previous_rescues_kept"])
            stretch=dict(residual95=strict["remaining_before"]>0 and strict["residual95_margin"]["ci99"][0]>=0,
                         complete_residual=strict["remaining_before"]>0 and strict["still_missed"]==0)
        else:
            crit.update(strict_over_curvature=strict["new_vs_curvature"]["ci99"][0]>0,veto_wins=strict["veto_wins_given_back"]==0)
        criteria[f]=crit
    assert criteria==s["criteria"] and stretch==s["stretch"] and all(all(a.values()) for a in criteria.values())==s["passed"]
    pay=6*n*256
    assert (distinct,pay,pay*6,pay+distinct)==tuple(s[k] for k in ("distinct_final_offers","paid_per_solver","six_logical_calls","physical_fork_calls"))
    return dict(centers=n,cases=6*n,raw_sha256=raw.hexdigest(),ordered_group_hashes_sha256=group_hash.hexdigest(),
                unique_center_patterns=len(patterns),audit_groups=len(ids),examples=len(wanted),criteria=criteria,stretch=stretch)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    data=p.parse_args().data
    plan=json.loads((data/"audit-groups.json").read_text())
    examples=json.loads((data/"example-ids.json").read_text())
    result={}
    for name in design.PANELS:
        result[name]=audit(data,name,plan[name],{k:v for k,v in examples.items() if v[0]==name})
        print(name,result[name]["cases"],flush=True)
    write_json(data/"audit.json",result)
