"""Read all raw groups without NumPy and independently recover counts, confidence bounds and replay IDs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
from experiments.affine_finish.common import sha,write_json
from experiments.budget_three_valleys.audit import verify_interval
from experiments.plateau_finish.audit import scores as old_scores
from experiments.short_flank import design,lock


def scores(b):
    base=old_scores(b&511);new=bool(b&512)
    assert not new or b&192==64 and not b&256
    return (*base,base[1] if new else base[-1])


def stats(table,columns,row,n):
    w=len(columns)
    assert row["cases"]==w*n
    for name,bit in (("short_flank_chosen",512),("incumbent_plateau_chosen",256)):
        assert row[name]==sum(mult*sum(bool(c[i]&bit) for i in columns) for c,mult in table.items())
    for label,lev in (("strict",2),("coarse",1)):
        report=row[label];ct=Counter();hits=[0]*7;saved=[0]*3;lost=[0]*3;square=[0]*4;nz=[0]*4;margin=0
        for cells,mult in table.items():
            center=[0]*4
            for i in columns:
                hh=[int(v>=lev) for v in scores(cells[i])]
                for k,h in enumerate(hh): hits[k]+=mult*h
                c,j,_,inc,z=hh[2:]
                for k,delta in enumerate((z-inc,z-c,inc-c)):
                    saved[k]+=mult*(delta>0);lost[k]+=mult*(delta<0);center[k]+=delta
                orig=c and not j;early=orig and inc;before=c and not inc;win=j and not c
                fields=(("original_veto_losses",orig),("prior_cumulative_rescues",early),("prior_cumulative_kept",early and z),
                        ("remaining_before",before),("additional_recovered",before and z),("still_missed",before and not z),
                        ("cumulative_recovered",orig and z),("original_veto_wins",win),("original_veto_wins_kept",win and z),
                        ("veto_wins_given_back",win and not z))
                for field,value in fields: ct[field]+=mult*value
                center[3]+=100*(z-inc)-95*int(before)
            for k,value in enumerate(center): square[k]+=mult*value*value;nz[k]+=mult*(value!=0)
            margin+=mult*center[3]
        assert hits==[report["hits"][role] for role in design.ROLES]
        for field,value in ct.items(): assert value==report[field],field
        for k,key in enumerate(("new_vs_incumbent","new_vs_curvature","incumbent_vs_curvature")):
            vals=report[key];assert (saved[k],lost[k],nz[k])==(vals["saved"],vals["lost"],vals["nonzero_centers"])
            verify_interval(vals,n,w,saved[k]-lost[k],square[k])
        verify_interval(report["residual95_margin"],n,w*100,margin,square[3])
        assert nz[3]==report["residual95_margin"]["nonzero_centers"]
        for frac,num,den in (("additional_fraction","additional_recovered","remaining_before"),
                              ("cumulative_fraction","cumulative_recovered","original_veto_losses")):
            assert report[frac]==(ct[num]/ct[den] if ct[den] else None)


def audit(data,panel,plan,examples):
    s=json.loads((data/(panel+".json")).read_text())
    n,seed=design.PANELS[panel]
    assert (n,seed,6*n,lock.SELECTION_SHA256)==(s["centers"],s["seed"],s["cases"],s["selection_sha256"])
    params=json.loads((data/"parameters.json").read_text())["panels"][panel]
    assert sha(data/(panel+".params"))==params["sha256"]==s["parameter_sha256"]
    signatures={};index=0;raw=hashlib.sha256();dig=hashlib.sha256()
    # Signature stores the six exact depth bytes as well as the earlier decision bits.
    with (data/(panel+".bin")).open("rb") as f:
        while chunk:=f.read(2048*848):
            assert len(chunk)%848==0;raw.update(chunk)
            for pos in range(0,len(chunk),848):
                mask=int.from_bytes(chunk[pos+384:pos+432],"little")
                dig.update(chunk[pos+816:pos+848])
                old=struct.iter_unpack("<IH",chunk[pos:pos+384])
                new=struct.iter_unpack("<IH",chunk[pos+432:pos+816])
                for (lo,hi),(dl,dh) in zip(old,new,strict=True):
                    signature=(((lo|(hi<<32))<<48)|(dl|(dh<<32)))<<6|(mask&63);mask>>=6
                    t=signatures.get(signature)
                    if t is None: signatures[signature]=[1,index,index]
                    else: t[0]+=1;t[2]=index
                    index+=1
                assert mask==0
    assert index==n and raw.hexdigest()==s["raw_sha256"]
    tabs=[Counter(),Counter(),Counter()];depths=[Counter() for _ in range(6)];edges={};distinct=0
    for sig,(mult,first,last) in signatures.items():
        plateau=sig&63;new=(sig>>6)&((1<<48)-1);base=sig>>54;codes=[]
        for col,(fam,w,_) in enumerate(design.CELLS):
            depth=(new>>(8*col))&255
            assert depth in (0,lock.RULE.depth);depths[col][str(depth)]+=mult
            b=(base>>(8*col))&255|((plateau>>col)&1)<<8|int(depth!=0)<<9
            codes.append(b);p,v,c,_,_,inc,z=scores(b)
            distinct+=mult*bool(b&16)
            events=[]
            for target,k in (("coarse",1),("strict",2)):
                for ref,score in (("incumbent",inc),("curvature",c)):
                    if (score>=k)!=(z>=k): events.append(f"{target}/{ref}/"+("gain" if z>=k else "loss"))
            if depth and p==v:events.append("changed_tie")
            for event in events:
                key=f"{panel}/{fam}/{w}/{event}"
                lo,hi,_=edges.get(key,(n,-1,col));edges[key]=min(lo,first),max(hi,last),col
        for i,t in enumerate(tabs):t[tuple(codes[2*i:2*i+2])]+=mult
    assert [dict(x) for x in depths]==s["accepted_depths_by_cell"]
    ids={(n//64-1)*i//8 for i in range(9)};want={}
    for key,(lo,hi,col) in edges.items():ids.update((lo//64,hi//64));want[key]=[panel,lo,col]
    assert sorted(ids)==plan and want==examples
    all_criteria={}
    for fam,table in zip(design.FAMILIES,tabs,strict=True):
        assert sum(table.values())==n
        row=s["groups"][fam];stats(table,(0,1),row,n)
        for j,w in enumerate((.015,.06)): stats(table,(j,),row["widths"][str(w)],n)
        strict,coarse=row["strict"],row["coarse"]
        criteria=dict(all_incumbent_strict=strict["new_vs_incumbent"]["lost"]==0,all_incumbent_coarse=coarse["new_vs_incumbent"]["lost"]==0)
        if fam=="linear_well":
            criteria.update(positive_residual=strict["remaining_before"]>0,strict_gain=strict["new_vs_incumbent"]["ci99"][0]>0,
                        coarse_net=coarse["new_vs_incumbent"]["net"]>=0,all_prior_rescues=strict["prior_cumulative_kept"]==strict["prior_cumulative_rescues"])
            stretch=dict(residual95=strict["remaining_before"]>0 and strict["residual95_margin"]["ci99"][0]>=0,
                         complete_residual=strict["remaining_before"]>0 and strict["still_missed"]==0)
        else:
            criteria.update(strict_over_curvature=strict["new_vs_curvature"]["ci99"][0]>0,all_veto_wins=strict["veto_wins_given_back"]==0)
        all_criteria[fam]=criteria
    assert all_criteria==s["criteria"] and stretch==s["stretch"] and all(all(v.values()) for v in all_criteria.values())==s["passed"]
    pay=n*6*256
    assert (pay,7*pay,pay+distinct,distinct)==tuple(s[k] for k in ("paid_per_solver","seven_logical_calls","physical_fork_calls","distinct_final_offers"))
    return dict(centers=n,cases=6*n,raw_sha256=raw.hexdigest(),ordered_group_hashes_sha256=dig.hexdigest(),unique_signatures=len(signatures),
                groups_checked=len(ids),examples=len(want),criteria=all_criteria,stretch=stretch)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    d=p.parse_args().data;plan=json.loads((d/"audit-groups.json").read_text());examples=json.loads((d/"example-ids.json").read_text())
    reports={}
    for name in design.PANELS:
        reports[name]=audit(d,name,plan[name],{k:v for k,v in examples.items() if name==v[0]})
        print(name,reports[name]["cases"],flush=True)
    write_json(d/"audit.json",reports)
