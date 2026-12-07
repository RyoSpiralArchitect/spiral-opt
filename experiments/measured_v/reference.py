"""Rebuild native group commitments with public callbacks and separately paid diagnostic probes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct

from experiments.affine_finish.common import write_json
from experiments.affine_finish.solver import PAIR
from experiments.background_crossing import reference as old_ref
from experiments.flank_reopen import route
from experiments.measured_v import design, geometry, run
from experiments.three_valleys.prepare import PARAM

BOUNDS=(-16.,16.)
GROUP_BYTES=44
N=len(design.CELLS)


def one(raw, center, slot, rules):
    old_blob,row,guard,old_example=old_ref.verify_case(raw,center,slot)
    prefix=[PAIR.unpack_from(old_blob,11+16*j) for j in range(257)]
    base=prefix[:254];plan,native,last=prefix[254:257]
    parent_x=old_example["parent_x"]
    p=PARAM.unpack(raw);tick,family,w,reg=design.CELLS[slot]
    from experiments.background_crossing.design import shape
    depth=shape(p[0],reg)[1]
    f=design.objective(p,family,w,reg)
    grade=lambda y:sum(y+depth<=t for t in (.01,.001,1e-8))
    y0=min(y for _,y in base);p254=grade(y0);p255=grade(min(y0,plan[1]))
    parent=old_blob[1]
    prev=route(dict(prefix[:255]),BOUNDS,native[0])
    legacy=old_blob[2] if prev["offer"]["curvature"] else parent
    anchor=sum(old_example["crossing_gap"]<=t for t in (.01,.001,1e-8))
    flags=distance=balance=0;band=4;half_ok=full_ok=False
    early=p254;half=full=parent
    payload=b""; extras={}; known=dict((q for q in (plan,native,last)))
    def pay(x):
        if x not in known and x not in extras: extras[x]=f(x)
        return known[x] if x in known else extras[x]
    g=geometry.offer(base,BOUNDS,plan[0])
    if g:
        vy=pay(g["probe"]);early=grade(min(y0,vy))
        end=geometry.correction(g,vy,plan[0])
        flags=g["mask"]&127;distance=g["distance"];balance=g["balance"]
        band=end["window"];half_ok=end["half_ok"];full_ok=end["full_ok"]
        half=grade(min(y0,vy,pay(end["half"])))
        full=grade(min(y0,vy,pay(end["full"])))
        payload=struct.pack("<9d",g["bottom"],g["y"],g["probe"],g["steep"],g["drop"],g["predicted"],
                            vy,end["half"],end["full"])
    word=sum(v<<(2*i) for i,v in enumerate((p254,p255,parent,early,legacy,half,full,anchor)))
    word|=flags<<16|distance<<23|balance<<25|band<<27|int(half_ok)<<30|int(full_ok)<<31
    blob=old_blob+payload+struct.pack("<IB",word,len(extras))+b"".join(struct.pack("<dd",x,y) for x,y in extras.items())
    old_count=old_blob[11+257*16+len(row)+len(guard)+(144 if row else 0)]
    for idx in rules:
        policy=design.RULES[idx]
        active=bool(policy and g and design.active(policy,g["mask"],distance,balance))
        if active:
            action=design.ACTIONS[policy[4]] if band<=policy[3] else "return"
            x=end[action] if action!="return" else plan[0]
            expected=base+[(g["probe"],vy),(x,pay(x))]
        else:
            final=last if parent_x==last[0] else native
            expected=base+[plan,final]
        actual,trace=old_ref.measured(run,idx,f,tick/8)
        assert actual["observations"]==expected and actual["decision"]["reserved"]==active,(center,slot,idx)
        assert trace==b"".join(PAIR.pack(*p) for p in expected)
    return blob,word,(int(native[0]!=last[0]),old_count,len(extras))


def center_result(job):
    raw,idx,rules=job
    h=hashlib.sha256(b"spiral-opt/measured-v/center/v1\0"+raw)
    words=[];counts=[0,0,0]
    for s in range(N):
        blob,w,c=one(raw,idx,s,rules);h.update(blob);words.append(w)
        counts=[a+b for a,b in zip(counts,c)]
    return h.digest(),struct.pack("<"+"I"*N,*words),counts


def check(folder,params,panel,indices,rules,workers):
    records=[]
    with params.open("rb") as pf,(folder/(panel+".codes")).open("rb") as cf,(folder/(panel+".groups")).open("rb") as gf,ProcessPoolExecutor(workers) as pool:
        for g in indices:
            start=g*design.GROUP
            h=hashlib.sha256(b"spiral-opt/measured-v/group/v1\0"+panel.encode()+b"\0"+struct.pack("<Q",start))
            pf.seek(PARAM.size*start); cf.seek(4*N*start)
            jobs=[(pf.read(PARAM.size),i,rules) for i in range(start,start+design.GROUP)]
            counts=[0,0,0]
            for digest,words,c in pool.map(center_result,jobs,chunksize=4):
                h.update(digest)
                assert cf.read(len(words))==words,(panel,g,"outcome words")
                counts=[a+b for a,b in zip(counts,c)]
            gf.seek(g*GROUP_BYTES)
            assert gf.read(GROUP_BYTES)==h.digest()+struct.pack("<III",*counts),(panel,g,"group")
            records.append(dict(group=g,sha256=h.hexdigest(),extra=counts))
    cases=len(records)*design.GROUP*N
    return dict(panel=panel,rules=rules,cases=cases,group_checks=records,
                full_solver_runs=cases*(4+len(rules)),full_solver_callback_calls=256*cases*(4+len(rules)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("params",type=Path);p.add_argument("panel");p.add_argument("out",type=Path)
    p.add_argument("--groups",nargs="+",type=int,required=True);p.add_argument("--rules",nargs="+",type=int,required=True)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();write_json(a.out,check(a.folder,a.params,a.panel,a.groups,a.rules,a.workers))
