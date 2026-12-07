"""Rebuild complete native group commitments using independently executed public callbacks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import struct
from experiments import inner_band, long_slope
from experiments.affine_finish.common import write_json
from experiments.affine_finish.solver import PAIR
from experiments.three_valleys.prepare import PARAM, unpack_block
from experiments.phase_slope import run, design

GROUP=64
STRIDE=GROUP*48+32
SLOPE=struct.Struct("<IBBBB12d")

def center(packed, index, published=False):
    block=unpack_block(PARAM.unpack(packed),"familiar")
    h=hashlib.sha256(b"spiral-opt/phase-slope/center/v1\0"+packed)
    scores=bytearray(); extra=Counter()
    for tick in design.PHASE_TICKS:
        for cell,(family,width,budget) in enumerate(design.CELLS):
            obj,bounds,minimum,scale=design.objective(block,family,width)
            traces={}
            for mode in ("native","v","exterior","fine","raw"):
                result=run(mode,obj,bounds,budget,phase=tick/4,capture=True)
                trace=b"".join(PAIR.pack(*pt) for pt in result["observations"])
                assert len(trace)==4096 and result["logical"]==result["physical"]==256
                assert hashlib.sha256(trace).hexdigest()==result["evaluations_sha256"]
                assert result["fun"]==min(y for _,y in result["observations"])
                traces[mode]=trace
                if tick==0 and published and mode in ("exterior","fine"):
                    method=partial(inner_band.run,"exterior_window") if mode=="exterior" else partial(long_slope.run,"fine")
                    old=method(obj,bounds,budget,True)
                    assert b"".join(PAIR.pack(*v) for v in old["observations"])==trace
            native,vertex=traces["native"],traces["v"]
            d=result["decision"]["offer"]
            for mode,trace in traces.items():
                use=(mode=="v" or mode not in ("native","v") and d["exterior"] or
                     mode=="fine" and d["fine_add"] or mode=="raw" and d["raw_add"])
                assert trace==(vertex if use else native)
            assert native[:-16]==vertex[:-16] and (native[-16:]!=vertex[-16:])==(d["native"]!=d["vertex"])
            def category(trace):
                gap=max(0.,(min(y for _,y in PAIR.iter_unpack(trace))-minimum)/scale)
                return int(gap<=.001)+int(gap<=.01)
            code=(category(native) | category(vertex)<<2 | int(d["native"]!=d["vertex"])<<4 |
                  int(d["curvature"])<<5 | int(d["veto"])<<6 | int(d["bilateral"])<<7)
            flags=int(d["exterior"]) | int(d["eligible"])<<1 | int(d["fine_add"])<<2 | int(d["raw_add"])<<3
            scores.extend((code,flags))
            h.update(bytes((tick%256,cell,code,flags))+native+vertex[-16:])
            if d["eligible"]:
                h.update(SLOPE.pack(index,design.PHASE_TICKS.index(tick),cell,code,flags,*d["geometry"]))
            extra["published_comparisons"]+=2*int(tick==0 and published)
    return bytes(scores),h.digest(),extra["published_comparisons"]

def one(job):
    packed,index,published=job
    return center(packed,index,published)

def verify(folder,panel,ids,workers):
    summaries=[]
    with (folder/(panel+".params")).open("rb") as source, (folder/(panel+".ledger")).open("rb") as table, ProcessPoolExecutor(workers) as pool:
        for group in ids:
            start=group*64
            table.seek(group*STRIDE); expected=table.read(STRIDE)
            source.seek(start*PARAM.size)
            jobs=[(source.read(PARAM.size),start+i,i==0) for i in range(64)]
            h=hashlib.sha256(b"spiral-opt/phase-slope/group/v1\0"+panel.encode()+b"\0"+struct.pack("<Q",start))
            comparisons=0
            for i,(codes,commit,n) in enumerate(pool.map(one,jobs,chunksize=2)):
                assert expected[i*48:(i+1)*48]==codes,(panel,start+i)
                h.update(commit);comparisons+=n
            assert h.digest()==expected[-32:],(panel,group)
            summaries.append(dict(group=group,sha256=h.hexdigest(),published_comparisons=comparisons))
    write_json(folder/(panel+"-reference.json"),dict(groups=summaries,phase_cases=len(ids)*64*24,
        public_policy_runs=len(ids)*64*24*5,matched_paid_evaluations=len(ids)*64*24*5*256))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("panel");p.add_argument("groups",nargs="+",type=int)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args();verify(a.folder,a.panel,a.groups,a.workers)
