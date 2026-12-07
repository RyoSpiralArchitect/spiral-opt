"""Replay ordered objectives through the public callback solvers on full groups and stratified examples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from pathlib import Path
import struct

from experiments import valley_scale
from experiments.affine_finish.common import write_json
from experiments.affine_finish.solver import PAIR
from experiments.three_valleys.prepare import PARAM
from experiments.flank_reopen import design,run,selected

GROUP_BYTES=32+2*len(design.CELLS)*10
ROW=struct.Struct("<IBBBBI")
GEOMETRY=struct.Struct("<6d")


def case(raw,slot):
    p=PARAM.unpack(raw)
    tick,family,width,depth,changed=design.CELLS[slot]
    fun=design.previous.objective(p,family,width,depth,changed)
    def callback(solver,mode):
        actual=[]
        def observed(x):
            if len(actual)>=256: raise AssertionError("over budget")
            y=fun(x);actual.append((x,y));return y
        r=solver(mode,observed,(-16.,16.),256,tick/8,capture=True)
        assert r["observations"]==actual and r["physical"]==r["logical"]==len(actual)==256
        trace=b"".join(PAIR.pack(*item) for item in actual)
        assert hashlib.sha256(trace).hexdigest()==r["evaluations_sha256"]
        return r,trace
    native,nt=callback(valley_scale.run,"native")
    vertex,vt=callback(valley_scale.run,"v")
    old,ot=callback(valley_scale.run,"integrated")
    opt,ct=callback(run,"selected")
    assert nt[:-16]==vt[:-16] and ot[:-16]==nt[:-16] and ct[:-16]==nt[:-16]
    d=opt["decision"];offer=d["offer"]
    assert offer==vertex["decision"]["offer"]
    assert ot==(vt if d["parent_v"] else nt) and ct==(vt if d["use_v"] else nt)
    assert d["parent_v"]==old["decision"]["use_v"]
    cat=lambda x:int(x["fun"]+1<=.01)+int(x["fun"]+1<=.001)
    code=cat(native) | cat(vertex)<<2 | int(nt[-16:]!=vt[-16:])<<4 | int(offer["curvature"])<<5 | int(offer["veto"])<<6 | int(offer["bilateral"])<<7
    packed=struct.pack("<5BI",slot,code,d["flags"],d["status"],int(d["parent_v"]),d["bits"])+nt+vt[-16:]
    if d["status"]!=255: packed+=GEOMETRY.pack(*d["geometry"])
    extra=dict(old_gap=old["fun"]+1,selected_gap=opt["fun"]+1,parent_point=old["observations"][-1][0],
               selected_point=opt["observations"][-1][0],trace_sha256=opt["trace_sha256"])
    return packed, (code,d["status"],0,d["bits"]),extra


def full_center(raw):
    h=hashlib.sha256(b"spiral-opt/flank-reopen/center/v1\0"+raw)
    for slot in range(len(design.CELLS)): h.update(case(raw,slot)[0])
    return h.digest()


def groups(folder,params,panel,indices,workers):
    checked=[]
    with ProcessPoolExecutor(workers) as pool, params.open("rb") as src,(folder/(panel+".groups")).open("rb") as ledger:
        for g in indices:
            begin=g*design.GROUP
            src.seek(begin*PARAM.size)
            jobs=[src.read(PARAM.size) for _ in range(design.GROUP)]
            h=hashlib.sha256(b"spiral-opt/flank-reopen/group/v1\0"+panel.encode()+b"\0"+struct.pack("<Q",begin))
            for digest in pool.map(full_center,jobs,chunksize=4): h.update(digest)
            ledger.seek(g*GROUP_BYTES)
            assert ledger.read(32)==h.digest(),(panel,g,"ordered observations")
            checked.append(dict(group=g,sha256=h.hexdigest()))
    runs=len(indices)*design.GROUP*len(design.CELLS)*4
    return dict(groups=checked,cases=runs//4,public_runs=runs,callback_calls=runs*256)


def single(job):
    raw,row=job
    center,slot,*expected=row
    packed,actual,detail=case(raw,slot)
    assert tuple(expected)==actual,(center,slot,expected,actual)
    return hashlib.sha256(packed).digest(),detail


def examples(folder,params,panel,workers):
    from experiments.flank_reopen import data
    import numpy as np
    rows=data.read_rows(folder/(panel+".rows"))
    take=data.choose(design.RULES[selected()],rows).astype("u8")
    key=(((rows["slot"].astype("u8")*5+rows["status"])*16+(rows["code"]&15))*2+take)
    _,first=np.unique(key,return_index=True)
    _,last=np.unique(key[::-1],return_index=True)
    chosen=np.unique(np.concatenate((first,len(rows)-1-last))).astype(int)
    jobs=[]
    with params.open("rb") as f:
        for i in chosen:
            row=ROW.unpack(rows[i].tobytes())
            f.seek(row[0]*PARAM.size)
            jobs.append((f.read(PARAM.size),row))
    examples={}
    h=hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool:
        for (_,row),(digest,detail) in zip(jobs,pool.map(single,jobs,chunksize=4)):
            h.update(digest)
            center,slot,code,status,_,bits=row
            if slot in design.PRIMARY and (code&3)<2 and (code>>2)&3==2:
                saved=design.RULES[selected()].choose(status,bits)
                kind=f"{design.CELLS[slot][2]}/"+("saved" if saved else "missed")
                if kind not in examples: examples[kind]=dict(center=center,slot=slot,status=status,**detail)
    return dict(cases=len(jobs),public_runs=len(jobs)*4,callback_calls=len(jobs)*4*256,
                strata="first and last per slot, status, endpoint categories and locked choice",
                example_sha256=h.hexdigest(),examples=examples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("params",type=Path);p.add_argument("panel");p.add_argument("out",type=Path)
    p.add_argument("--groups",type=int,nargs="+");p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    answer=(groups(args.folder,args.params,args.panel,args.groups,args.workers) if args.groups else
            examples(args.folder,args.params,args.panel,args.workers))
    write_json(args.out,answer)
    print(args.panel,answer["cases"],answer["callback_calls"],flush=True)
