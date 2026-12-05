"""Replay complete 64-center groups through the seven predecessors and five exterior/slope policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from itertools import repeat
import json
from pathlib import Path
from experiments import inner_band
from experiments.affine_finish.common import write_json
from experiments.long_slope import design, run
from experiments.short_flank import replay as previous
from experiments.three_valleys.prepare import PARAM,unpack_block
from experiments.three_valleys.replay import recorded

MODES=("exterior","all","window","cap","fine")


def group(data,panel,number):
    first=64*number
    with (data/(panel+".ledger")).open("rb") as source:
        source.seek(number*1120);record=source.read(1120)
    masks=[int.from_bytes(record[i:i+48],"little") for i in range(848,1088,48)]
    parent=hashlib.sha256(previous.header("group",panel,first))
    traces=hashlib.sha256()
    with (data/(panel+".params")).open("rb") as params:
        params.seek(first*PARAM.size)
        for idx in range(first,first+64):
            packed=params.read(PARAM.size);block=unpack_block(PARAM.unpack(packed),"familiar")
            center=hashlib.sha256(previous.header("center",panel,idx)+packed)
            for col,cell in enumerate(design.CELLS):
                pos=(idx-first)*6+col
                code,plateau,depth,events,trace,_=previous.public_case(block,cell)
                assert (code,plateau,depth)==(record[pos],bool(record[384+pos//8]>>(pos%8)&1),record[432+pos])
                center.update(events);traces.update(trace)
                old=events[:256*16];v=old[:-16]+events[256*16:257*16]
                inherited=bool(code&32) and (not code&64 or bool(code&128) or plateau or depth>0)
                exterior=bool(masks[0]>>pos&1)
                f,w,k=cell;objective,bounds,_,_=design.objective(block,f,w)
                for j,mode in enumerate(MODES):
                    solver=partial(inner_band.run,"exterior_window") if j==0 else partial(run,mode)
                    state,raw=recorded(solver,objective,bounds,k)
                    added=bool(masks[j]>>pos&1)
                    assert raw==(v if inherited or exterior or added else old)
                    decision=state["decision"]["final_offer"]
                    assert decision["band_votes"]["exterior_window"]==exterior
                    if j:assert decision["slope_added_v"]==added
                    traces.update(bytes.fromhex(state["trace_sha256"]))
            parent.update(center.digest())
    assert parent.digest()==record[816:848]
    return traces.digest()


def replay(data,panel,workers):
    n=json.loads((data/(panel+"-ledger.json")).read_text())["groups"]
    examples=json.loads((data/(panel+"-examples.json")).read_text())
    ids=sorted({0,n//2,n-1}|{e["center"]//64 for e in examples.values()})
    digest=hashlib.sha256()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for h in pool.map(group,repeat(data),repeat(panel),ids):digest.update(h)
    cases=384*len(ids)
    write_json(data/(panel+"-groups.json"),dict(groups=ids,cases=cases,logical_roles=12,public_runs=12*cases,
               physical_evaluations=12*256*cases,public_traces_sha256=digest.hexdigest()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel")
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args();replay(args.data,args.panel,args.workers)
