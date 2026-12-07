"""Match complete native trace commitments to actual public callback runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct

from experiments import valley_scale, flank_reopen
from experiments.affine_finish.common import write_json
from experiments.affine_finish.solver import PAIR
from experiments.background_crossing import design, run
from experiments.three_valleys.prepare import PARAM

GROUP_BYTES=32+len(design.CELLS)*7*2


def measured(solver,policy,fun,phase):
    paid=[]
    def f(x):
        assert len(paid)<256
        y=fun(x);paid.append((x,y));return y
    out=solver(policy,f,(-16,16),phase=phase,capture=True)
    assert paid==out["observations"] and len(paid)==out["physical"]==out["logical"]==256
    trace=b"".join(PAIR.pack(x,y) for x,y in paid)
    assert hashlib.sha256(trace).hexdigest()==out["evaluations_sha256"]
    return out,trace


def verify_case(raw,center,slot,historical=False):
    p=PARAM.unpack(raw)
    if historical:
        tick,family,width,depth,changed=design.parent.CELLS[slot]
        fun=design.parent.previous.objective(p,family,width,depth,changed)
        true_depth=1.
    else:
        tick,family,width,regime=design.CELLS[slot]
        fun=design.objective(p,family,width,regime)
        true_depth=design.shape(p[0],regime)[1]
    phase=tick/8
    native,nt=measured(valley_scale.run,"native",fun,phase)
    vertex,vt=measured(valley_scale.run,"v",fun,phase)
    parent,pt=measured(flank_reopen.run,119,fun,phase)
    selected,st=measured(run,"diagnostic",fun,phase)
    assert nt[:-16]==vt[:-16]==pt[:-16]==st[:-16]
    d=selected["decision"];old=d["previous"]
    assert pt[-16:]==(vt[-16:] if d["incumbent_v"] else nt[-16:])
    assert d["incumbent"]==parent["observations"][-1][0]
    grade=lambda y:sum(y+true_depth<=t for t in (.01,.001,1e-8))
    pc,vc=grade(parent["fun"]),grade(vertex["fun"])
    head=struct.pack("<7BI",slot,pc,vc,old["flags"],old["status"],d["incumbent_v"],d["eligible"],old["bits"])
    blob=head+nt+vt[-16:]
    row=features=b""
    extras={}
    if d["eligible"]:
        b=min(y for _,y in native["observations"][:-1])
        nx,ny=native["observations"][-1];vx,vy=vertex["observations"][-1]
        known={nx:ny,vx:vy}
        row=struct.pack("<IBBBB",center,slot,pc,vc,0)
        coords=b""
        for win,choices in d["models"]:
            actions=cats=0
            for a,x in enumerate(choices):
                coords+=struct.pack("<d",x)
                if x!=nx: actions |= 1<<a
                if x not in known:
                    known[x]=fun(x);extras[x]=known[x]
                cats|=grade(min(b,known[x]))<<(2*a)
            row+=struct.pack("<4B",win,actions,cats,0)
        features=struct.pack("<4d",*d["guard"])
        blob+=row+features+coords
    # The original callback stream is big-endian. The native extension appends
    # each additional diagnostic endpoint as two little-endian binary64 values.
    blob+=struct.pack("<B",len(extras))+b"".join(struct.pack("<dd",x,y) for x,y in extras.items())
    example=dict(center=center,slot=slot,parent_gap=parent["fun"]+true_depth,old_v_gap=vertex["fun"]+true_depth,
                 crossing_gap=selected["fun"]+true_depth,parent_x=d["incumbent"],selected_x=d["final_point"],
                 trace_sha256=selected["trace_sha256"])
    return blob,row,features,example


def center_record(args):
    idx,raw=args
    h=hashlib.sha256(b"spiral-opt/background-crossing/center/v1\0"+raw)
    for s in range(len(design.CELLS)):
        h.update(verify_case(raw,idx,s)[0])
    return h.digest()


def groups(folder,params,panel,indices,workers):
    records=[]
    with params.open("rb") as f,(folder/(panel+".groups")).open("rb") as stream,ProcessPoolExecutor(workers) as pool:
        for g in indices:
            start=g*design.GROUP;f.seek(start*PARAM.size)
            jobs=[(start+i,f.read(PARAM.size)) for i in range(design.GROUP)]
            h=hashlib.sha256(b"spiral-opt/background-crossing/group/v1\0"+panel.encode()+b"\0"+struct.pack("<Q",start))
            for dg in pool.map(center_record,jobs,chunksize=4): h.update(dg)
            stream.seek(g*GROUP_BYTES)
            assert stream.read(32)==h.digest(),(panel,g,"paid trace")
            records.append(dict(group=g,sha256=h.hexdigest()))
    cases=len(indices)*design.GROUP*len(design.CELLS)
    return dict(groups=records,cases=cases,public_runs=4*cases,callback_calls=1024*cases)


def one(job):
    raw,center,slot,previous,row,guard=job
    trace,actual,features,example=verify_case(raw,center,slot,previous)
    assert row==actual and guard==features,(center,slot,"terminal evidence")
    return hashlib.sha256(trace).digest(),example


def examples(folder,params,panel,previous,workers):
    import numpy as np
    from experiments.background_crossing import data
    rows=data.read(folder/(panel+".rows"),60 if previous else 54)
    feats=data.guard_values(folder/(panel+".guards"),rows)
    lock=json.loads(Path(__file__).with_name("results").joinpath("guard-selection.json").read_text())
    score,use=data.choose_id(rows,feats,lock["diagnostic"])
    key=((rows["slot"].astype("u8")*4+rows["parent"])*4+rows["vertex"])*8+2*score+use
    _,a=np.unique(key,return_index=True);_,b=np.unique(key[::-1],return_index=True)
    take=np.unique(np.concatenate([a,len(rows)-1-b]))
    if previous:
        witnesses=np.isin(rows["slot"],design.parent.PRIMARY)&(rows["parent"]<2)&(rows["vertex"]>=2)
        take=np.union1d(take,np.flatnonzero(witnesses))
    todo=[]
    with params.open("rb") as f:
        for i in take:
            row=rows[i];center=int(row["center"]);slot=int(row["slot"])
            f.seek(center*PARAM.size)
            todo.append((f.read(PARAM.size),center,slot,previous,row.tobytes(),feats[i].tobytes()))
    h=hashlib.sha256();sample={}
    with ProcessPoolExecutor(workers) as pool:
        for dg,ex in pool.map(one,todo,chunksize=4):
            h.update(dg)
            main=design.parent.PRIMARY if previous else design.PRIMARY
            if ex["slot"] in main:
                key=("recovered" if ex["parent_gap"]>.001 and ex["crossing_gap"]<=.001 else
                     "lost" if ex["parent_gap"]<=.001 and ex["crossing_gap"]>.001 else "other")
                sample.setdefault(key,ex)
    return dict(cases=len(todo),public_runs=4*len(todo),callback_calls=1024*len(todo),
                sha256=h.hexdigest(),examples=sample)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("params",type=Path);p.add_argument("panel");p.add_argument("out",type=Path)
    p.add_argument("--groups",nargs="+",type=int);p.add_argument("--previous",action="store_true");p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    result=(groups(a.folder,a.params,a.panel,a.groups,a.workers) if a.groups else
            examples(a.folder,a.params,a.panel,a.previous,a.workers))
    write_json(a.out,result);print(a.panel,result["cases"],result["callback_calls"],flush=True)
