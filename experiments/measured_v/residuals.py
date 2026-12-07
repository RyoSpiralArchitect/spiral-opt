"""Replay the paid two-query paths on old-V residuals and locate what changes at call 255."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

from experiments import flank_reopen
from experiments.affine_finish.common import write_json
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.measured_v import HERE, data, design, geometry, run
from experiments.three_valleys.prepare import PARAM


def one(job):
    center,slot,raw,diag=job
    par=PARAM.unpack(raw);tick,family,w,reg=design.CELLS[slot]
    obj=design.objective(par,family,w,reg); phase=tick/8
    d=shape(par[0],reg)[1]
    parent,pt=measured(flank_reopen.run,119,obj,phase)
    selected,st=measured(run,diag,obj,phase)
    control,ct=measured(run,design.control(diag),obj,phase)
    broad,bt=measured(run,9,obj,phase)
    assert len({t[:254*16] for t in (pt,st,ct,bt)})==1
    pre=parent["observations"][:254];plan,y255=parent["observations"][254]
    b,y=min(pre,key=lambda p:(p[1],p[0]));xs=sorted(dict(pre));i=xs.index(b)
    offer=parent["decision"]["offer"];v256=offer["vertex"];vy=obj(v256)
    assert parent["fun"]+d>.001 and min(y,y255,vy)+d<=.001
    hypothetical=geometry.offer(pre,(-16.,16.),float("nan"))
    g=geometry.offer(pre,(-16.,16.),plan)
    stats=dict(planned_inside_bracket=0<i<len(xs)-1 and xs[i-1]<plan<xs[i+1],planned_improves_best=y255<y,
               early_valid=g is not None,early_equals_planned=hypothetical is not None and hypothetical["probe"]==plan,
               early_equals_late=g is not None and g["probe"]==v256,
               probe_strict=False,height_observable=False,height_exact=False,
               broad_corrected=False,broad_strict=broad["fun"]+d<=.001,
               diagnostic_reserved=selected["decision"]["reserved"],diagnostic_strict=selected["fun"]+d<=.001,
               return_strict=control["fun"]+d<=.001)
    h=None
    if g is not None:
        assert broad["observations"][254][0]==g["probe"]
        pv=broad["observations"][254][1]
        h=.5*g["predicted"]+.5*pv
        stats.update(probe_strict=min(y,pv)+d<=.001,height_observable=True,height_exact=abs(h+d)<=1e-12,
                     broad_corrected=broad["decision"]["final_point"]!=plan)
    ex=dict(center=center,slot=slot,best_x254=b,displaced_x=plan,displaced_y=y255,
            early_probe_x=None if not g else g["probe"],old_last_v_x=v256,
            measured_mid_height_error=None if h is None else abs(h+d),parent_gap=parent["fun"]+d,
            selected_gap=selected["fun"]+d,return_gap=control["fun"]+d,broad_gap=broad["fun"]+d,
            evaluation_hash=selected["evaluations_sha256"])
    return stats,ex


def sample(folder,panel,old):
    pops=data.slots()
    if old:
        rows=np.fromfile(folder/(panel+".cases"),dtype=data.CHALLENGE)
        pairs={k:[(int(r["center"]),int(r["slot"])) for r in rows[np.isin(rows["slot"],ids)]]
               for k,ids in pops.items() if k!="nominal"}
    else:
        a=data.codes(folder/(panel+".codes"))
        pairs={}
        for name,ids in pops.items():
            if name=="nominal": continue
            result=[]
            for s in ids:
                v=a[:,s]
                good=(((v>>4)&3)<2)&(((v>>8)&3)>=2)
                result.extend((int(i),s) for i in np.flatnonzero(good))
            pairs[name]=sorted(result)
    return pairs


def inspect(folder,params,panel,old,out,workers):
    diag=json.loads((HERE/"results/selection.json").read_text())["diagnostic"]
    pops=sample(folder,panel,old)
    groups={};checked=0
    with params.open("rb") as f, ProcessPoolExecutor(workers) as pool:
        for name,pairs in pops.items():
            limit=256 if name=="primary" else 64
            selected=pairs if len(pairs)<=limit else [pairs[i] for i in np.linspace(0,len(pairs)-1,limit,dtype=int)]
            jobs=[]
            for c,s in selected:
                f.seek(PARAM.size*c);jobs.append((c,s,f.read(PARAM.size),diag))
            examples=[];counts={};order=hashlib.sha256()
            for stats,ex in pool.map(one,jobs,chunksize=4):
                for k,v in stats.items(): counts[k]=counts.get(k,0)+int(v)
                order.update(struct.pack("<IB",ex["center"],ex["slot"])+bytes.fromhex(ex["evaluation_hash"]))
                if len(examples)<2: examples.append(ex)
            groups[name]=dict(population=len(pairs),sample=len(selected),counts=counts,
                              callback_order_sha256=order.hexdigest(),examples=examples)
            checked+=len(jobs)
    write_json(out,dict(panel=panel,historical_challenge=old,diagnostic=diag,populations=groups,
                        total_cases=checked,extra_objective_calls=(4*256+1)*checked,
                        sampling="All primary residuals up to 256, and up to 64 evenly spaced center/slot pairs per transfer population."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("params",type=Path)
    p.add_argument("panel");p.add_argument("out",type=Path);p.add_argument("--old",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args();inspect(a.folder,a.params,a.panel,a.old,a.out,a.workers)
