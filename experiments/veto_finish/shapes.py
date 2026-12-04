"""Run four public callbacks on width- and center-matched smooth and linear floors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct

from experiments import affine_finish, gate_correction, local_ripple
from experiments.affine_finish.common import gap, sha, write_json
from experiments.flank_gate.study import estimate
from experiments.three_valleys import prepare, replay
from experiments.veto_finish import design, lock, run_locked

ARMS = (gate_correction.run_locked, affine_finish.run_locked, local_ripple.run_locked, run_locked)
NAMES = ("native","v","curvature","veto")
TAG = b"spiral-opt/veto-finish/shape/v1\0"


def part(job):
    name, first, buf = job
    records = bytearray()
    for off, values in enumerate(prepare.PARAM.iter_unpack(buf)):
        params = prepare.PARAM.pack(*values)
        block = prepare.unpack_block(values,"familiar")
        events = hashlib.sha256(TAG + bytes.fromhex(lock.SELECTION_SHA256) + name.encode() + b"\0"
                                + struct.pack("<Q",first+off) + params)
        for family,width,budget in design.SHAPE_CELLS:
            obj,bounds,minimum,scale = design.shape_case(block,family,width)
            runs = [replay.recorded(arm,obj,bounds,budget) for arm in ARMS]
            (p,pr),(v,vr),(c,cr),(s,sr) = runs
            e = s["decision"]["final_offer"]
            assert pr[:-16]==vr[:-16]==cr[:-16]==sr[:-16]
            assert sr==(pr if e["veto"] else cr)
            assert not e["veto"] or (e["features"] is not None and sr!=cr)
            flags = int(e["features"] is not None) | (int(e["veto"])<<1)
            categories = 0
            for j,(result,raw) in enumerate(runs):
                g = gap(result["fun"],minimum,scale)
                categories |= ((g<=.01)+(g<=.001))<<(2*j)
                events.update(bytes.fromhex(result["trace_sha256"]))
            code = bytes((categories,flags))
            events.update(code)
            records.extend(code)
        records.extend(events.digest())
    return records


def analyze(raw,name):
    n,_ = design.SHAPES[name]
    grid = design.SHAPE_CELLS
    stride=2*len(grid)+32
    assert len(raw)==n*stride
    groups={}
    for family in ("linear_well","quadratic_well"):
        cols=[j for j,cell in enumerate(grid) if cell[0]==family]
        totals={k:dict(saved=0,lost=0,squares=0,hits=[0]*4) for k in ("strict","coarse")}
        eligible=vetoes=0
        for i in range(n):
            data=[(raw[i*stride+2*j],raw[i*stride+2*j+1]) for j in cols]
            eligible += sum(bool(f&1) for _,f in data)
            vetoes += sum(bool(f&2) for _,f in data)
            for level,target in (("strict",2),("coarse",1)):
                t=totals[level]
                diffs=[]
                for code,_ in data:
                    hits=[int(((code>>(2*j))&3)>=target) for j in range(4)]
                    t["hits"]=[a+b for a,b in zip(t["hits"],hits)]
                    diffs.append(hits[3]-hits[2])
                t["saved"]+=diffs.count(1)
                t["lost"]+=diffs.count(-1)
                t["squares"]+=sum(diffs)**2
        for t in totals.values():
            net=t["saved"]-t["lost"]
            t.update(net=net,**estimate(net,t["squares"],n,len(cols)))
            t["hits"]=dict(zip(NAMES,t["hits"]))
        groups[family]=dict(cases=n*len(cols),eligible=eligible,vetoes=vetoes,**totals)
    return dict(panel=name,centers=n,cases=n*len(grid),public_calls=n*len(grid)*256*4,
                raw_sha256=hashlib.sha256(raw).hexdigest(),groups=groups)


def run(data,workers):
    manifest=json.loads((data/"parameters.json").read_text())
    for name,(n,seed) in design.SHAPES.items():
        path=data/(name+".params")
        assert manifest["panels"][name]==dict(centers=n,seed=seed,sha256=sha(path))
        params=path.read_bytes()
        assert len(params)==n*prepare.PARAM.size
        jobs=[(name,i,params[i*104:(i+32)*104]) for i in range(0,n,32)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            raw=b"".join(pool.map(part,jobs))
        for i in ((n-1)*k//16 for k in range(17)):
            assert part((name,i,params[i*104:(i+1)*104]))==raw[i*40:(i+1)*40]
        (data/(name+".bin")).write_bytes(raw)
        write_json(data/(name+".json"),analyze(raw,name))
        print(name,n,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--recount",action="store_true")
    args=p.parse_args()
    if args.recount:
        for name in design.SHAPES:
            assert analyze((args.data/(name+".bin")).read_bytes(),name)==json.loads((args.data/(name+".json")).read_text())
    else:
        run(args.data,args.workers)
