"""Recount six-byte centers with the standard library, including both-width paired variances."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
from experiments.affine_finish.common import sha, write_json
from experiments.bilateral_finish import design, lock
from experiments.budget_three_valleys.audit import verify_interval


def decode(b):
    p,v=b%4,(b//4)%4
    distinct,c,j,k=(bool(b&(1<<bit)) for bit in range(4,8))
    assert p<3 and v<3 and (distinct or p==v) and (not j or c and distinct) and (not k or j)
    return (p,v,v if c else p,p if j or not c else v,v if c and (not j or k) else p)


def check_rows(counter,indices,family,rows,n):
    width=len(indices)
    for label,level in (("strict",2),("coarse",1)):
        pop=[0]*5
        saved=[0]*3
        lost=[0]*3
        square=[0]*4
        nz=[0]*4
        opportunity=oldwins=missed=forfeit=net_margin=0
        for pair,freq in counter.items():
            effects=[0]*4
            for col in indices:
                hits=[int(x>=level) for x in decode(pair[col])]
                for k,h in enumerate(hits):
                    pop[k]+=freq*h
                c,j,r=hits[2:]
                opp=int(c>j)
                old=int(j>c)
                opportunity+=freq*opp
                oldwins+=freq*old
                missed+=freq*opp*(1-r)
                forfeit+=freq*old*(1-r)
                deltas=(r-j,r-c,j-c)
                for k,value in enumerate(deltas):
                    effects[k]+=value
                    saved[k]+=freq*(value==1)
                    lost[k]+=freq*(value==-1)
                effects[3]+=(100*(r-j)-95*opp if family=="linear_well" else 100*(r-c)-95*(j-c))
            net_margin+=freq*effects[3]
            for k,e in enumerate(effects):
                square[k]+=freq*e*e
                nz[k]+=freq*(e!=0)
        row=rows[label]
        assert pop==[row["hits"][r] for r in design.ROLES]
        for k,key in enumerate(("new_vs_veto","new_vs_curvature","veto_vs_curvature")):
            stat=row[key]
            assert (saved[k],lost[k],nz[k])==(stat["saved"],stat["lost"],stat["nonzero_centers"])
            verify_interval(stat,n,width,saved[k]-lost[k],square[k])
        verify_interval(row["margin95"],n,width*100,net_margin,square[3])
        assert nz[3]==row["margin95"]["nonzero_centers"]
        counts=(opportunity,opportunity-missed,missed,oldwins,oldwins-forfeit,forfeit)
        assert counts==tuple(row[k] for k in ("curvature_only","rescued","missed","veto_only","retained","given_back"))
        denominator=opportunity if family=="linear_well" else pop[3]-pop[2]
        numerator=pop[4]-(pop[3] if family=="linear_well" else pop[2])
        assert row["net_fraction"]==(numerator/denominator if denominator>0 else None)


def audit(data,name,expected_groups,expected_examples):
    s=json.loads((data/(name+".json")).read_text())
    n,seed=design.PANELS[name]
    assert (n,seed,6*n,lock.SELECTION_SHA256)==(s["centers"],s["seed"],s["cases"],s["selection_sha256"])
    par=json.loads((data/"parameters.json").read_text())["panels"][name]
    assert sha(data/(name+".params"))==s["parameters_sha256"]==par["sha256"]
    counts=Counter()
    bounds=[{} for _ in range(6)]
    raw_hash=hashlib.sha256()
    group_hash=hashlib.sha256()
    index=0
    with (data/(name+".bin")).open("rb") as f:
        while batch:=f.read(4096*416):
            assert len(batch)%416==0
            raw_hash.update(batch)
            codes=b"".join(batch[pos:pos+384] for pos in range(0,len(batch),416))
            for pos in range(384,len(batch),416):
                group_hash.update(batch[pos:pos+32])
            counts.update(struct.iter_unpack("6B",codes))
            for col in range(6):
                values=codes[col::6]
                for value in set(values):
                    byte=bytes((value,))
                    first=index+values.index(byte)
                    last=index+values.rindex(byte)
                    history=bounds[col].setdefault(value,[first,last])
                    history[1]=last
            index+=len(codes)//6
    assert index==n==sum(counts.values()) and raw_hash.hexdigest()==s["raw_sha256"]
    groups={(n//64-1)*i//8 for i in range(9)}
    examples={}
    for col,(family,width,_) in enumerate(design.CELLS):
        endpoints={}
        for code,(first,last) in bounds[col].items():
            p,v,c,j,r=decode(code)
            events=[]
            for label,level in (("strict",2),("coarse",1)):
                for ref,score in (("curvature",c),("veto",j)):
                    if (score>=level)!=(r>=level):
                        events.append(f"{label}/{ref}/"+("gain" if r>=level else "loss"))
            if code&128 and p==v:
                events.append("protected_tie")
            for event in events:
                a,b=endpoints.get(event,(n,-1))
                endpoints[event]=(min(a,first),max(b,last))
        for event,(first,last) in endpoints.items():
            groups.update((first//64,last//64))
            examples[f"{name}/{family}/{width}/{event}"]=[name,first,col]
    assert sorted(groups)==expected_groups and examples==expected_examples
    separate=[Counter(),Counter(),Counter()]
    distinct=0
    for row,frequency in counts.items():
        distinct+=frequency*sum(bool(b&16) for b in row)
        for i,table in enumerate(separate):
            table[row[2*i:2*i+2]]+=frequency
    checks={}
    literal={}
    for i,family in enumerate(design.FAMILIES):
        table=separate[i]
        report=s["groups"][family]
        assert report["cases"]==2*n
        for key,bit in (("vetoed",64),("protected",128)):
            assert report[key]==sum(frequency*sum(bool(v&bit) for v in pair) for pair,frequency in table.items())
        check_rows(table,(0,1),family,report,n)
        for j,width in enumerate((.015,.06)):
            check_rows(table,(j,),family,report["widths"][str(width)],n)
        strict=report["strict"]
        if i==0:
            checks[family]=dict(positive_opportunities=strict["curvature_only"]>0,
                strict_gain=strict["new_vs_veto"]["ci99"][0]>0,recover95=strict["margin95"]["ci99"][0]>=0,
                coarse_net=report["coarse"]["new_vs_veto"]["net"]>=0)
            literal[family]=strict["missed"]==0 and strict["new_vs_veto"]["lost"]==0
        else:
            checks[family]=dict(positive_previous_uplift=strict["veto_vs_curvature"]["net"]>0,
                strict_gain=strict["new_vs_curvature"]["ci99"][0]>0,retain95=strict["margin95"]["ci99"][0]>=0,
                coarse_net=report["coarse"]["new_vs_curvature"]["net"]>0)
            literal[family]=strict["given_back"]==0
    assert checks==s["checks"] and literal==s["literal"]
    assert all(all(v.values()) for v in checks.values())==s["passed"] and all(literal.values())==s["literal_passed"]
    pay=6*n*256
    assert (distinct,pay,5*pay,pay+distinct)==tuple(s[k] for k in
        ("distinct_final_offers","paid_per_arm","five_arms_without_sharing","physical_fork_calls"))
    return dict(centers=n,cases=6*n,unique_center_code_patterns=len(counts),raw_sha256=raw_hash.hexdigest(),
                ordered_group_hashes_sha256=group_hash.hexdigest(),audit_groups=len(groups),examples=len(examples),
                recounted_checks=checks,recounted_literal=literal)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    data=p.parse_args().data
    groups=json.loads((data/"audit-groups.json").read_text())
    examples=json.loads((data/"example-ids.json").read_text())
    result={}
    for panel in design.PANELS:
        result[panel]=audit(data,panel,groups[panel],{k:v for k,v in examples.items() if v[0]==panel})
        print(panel,result[panel]["cases"],flush=True)
    write_json(data/"audit.json",result)
