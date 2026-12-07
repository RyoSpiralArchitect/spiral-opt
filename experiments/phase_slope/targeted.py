"""Replay every eligible strict V opportunity and every threshold-changing selected control."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from experiments.affine_finish.common import write_json
from experiments.phase_slope import analysis, design, run
from experiments.three_valleys.prepare import PARAM,unpack_block

def batch(path,chunk):
    h=hashlib.sha256();ct=Counter()
    with path.open("rb") as stream:
        for index,pi,cell,oldcode,oldflags,g,predicted in chunk:
            stream.seek(index*PARAM.size)
            family,width,budget=design.CELLS[cell]
            fun,bounds,m,scale=design.objective(unpack_block(PARAM.unpack(stream.read(PARAM.size)),"familiar"),family,width)
            outputs={}
            for mode in ("native","v","exterior","fine","raw"):
                state=run(mode,fun,bounds,budget,phase=design.PHASE_TICKS[pi]/4)
                assert state["physical"]==budget and state["logical"]==budget
                gap=max(0.,(state["fun"]-m)/scale)
                outputs[mode]=(gap<=.001)+(gap<=.01)
                h.update(bytes.fromhex(state["trace_sha256"]))
            d=state["decision"]["offer"]
            assert d["geometry"]==g
            code=(outputs["native"]|(outputs["v"]<<2)|(int(d["native"]!=d["vertex"])<<4)|
                  (int(d["curvature"])<<5)|(int(d["veto"])<<6)|(int(d["bilateral"])<<7))
            flags=int(d["exterior"])|(int(d["eligible"])<<1)|(int(d["fine_add"])<<2)|(int(d["raw_add"])<<3)
            assert (code,flags)==(oldcode,oldflags)
            assert outputs["exterior"]==outputs["native"]
            assert outputs["fine"]==(outputs["v"] if flags&4 else outputs["native"])
            assert outputs["raw"]==(outputs["v"] if flags&8 else outputs["native"])
            h.update(struct.pack("<IBB?",index,pi,cell,predicted))
            ct[family]+=1
    return ct,h.digest()

def check(folder,panel,lookup,workers):
    a=analysis.rows(folder/(panel+".slopes"))
    table=json.loads(lookup.read_text()) if lookup else {}
    tasks=[];sampled=0
    for i,rec in enumerate(a):
        cell,code,flags,pi=map(int,(rec["cell"],rec["code"],rec["flags"],rec["phase"]))
        native=code&3;v=(code>>2)&3
        if native==v and i%1021: continue
        picked=False
        if table:
            row=table[str(design.PHASE_TICKS[pi])].get(rec["g"][8:].tobytes().hex())
            picked=bool(row and float.fromhex(row[0])<=rec["g"][1]<=float.fromhex(row[1]))
        strict=cell//2==0 and native<2 and v==2
        affected=native!=v and (bool(flags&12) or picked)
        if strict or affected or i%1021==0:
            tasks.append((int(rec["center"]),pi,cell,code,flags,tuple(rec["g"].tolist()),picked))
            sampled+=not (strict or affected)
    counts=Counter();h=hashlib.sha256()
    chunks=(tasks[i:i+64] for i in range(0,len(tasks),64))
    with ProcessPoolExecutor(workers) as pool:
        for ct,digest in pool.map(partial(batch,folder/(panel+".params")),chunks):
            counts.update(ct);h.update(digest)
    write_json(folder/(panel+"-targeted.json"),dict(phase_cases=len(tasks),sampled_other_cases=sampled,
        cases_by_family=counts,public_policy_runs=len(tasks)*5,paid_calls=len(tasks)*5*256,
        ordered_trace_commitment=h.hexdigest()))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("panel")
    p.add_argument("--lookup",type=Path);p.add_argument("--workers",type=int,default=8)
    a=p.parse_args();check(a.folder,a.panel,a.lookup,a.workers)
