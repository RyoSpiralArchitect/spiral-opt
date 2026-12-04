"""Explain every fresh strict linear residual using one separate public 256-call replay."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path
from experiments.affine_finish.common import write_json
from experiments.plateau_finish import design,run_locked
from experiments.three_valleys.prepare import PARAM,unpack_block
from experiments.three_valleys.replay import recorded

REASONS=("unavailable","nonflat","both_flat_short","rescued")


def jobs(path):
    # Old code must be a native-fails/V-succeeds veto that survived bilateral protection.
    mark=bytes(int((b&240)==112 and (b&3)<2 and ((b>>2)&3)==2) for b in range(256))
    with path.open("rb") as f:
        start=0
        while batch:=f.read(2048*464):
            for offset in range(0,len(batch),464):
                flags=int.from_bytes(batch[offset+384:offset+432],"little")
                choices=batch[offset:offset+384].translate(mark)
                pos=choices.find(b"\1")
                while pos!=-1:
                    row,col=divmod(pos,6)
                    if col<2: yield start+row,col,bool(flags&(1<<pos))
                    pos=choices.find(b"\1",pos+1)
                start+=64


def batch(data,name,ids):
    reasons=Counter()
    extent_hist=Counter()
    first={}
    with (data/(name+".params")).open("rb") as f:
        for idx,col,protected in ids:
            f.seek(idx*PARAM.size)
            block=unpack_block(PARAM.unpack(f.read(PARAM.size)),"familiar")
            fam,w,budget=design.CELLS[col]
            obj,bounds,minimum,scale=design.objective(block,fam,w)
            state,_=recorded(run_locked,obj,bounds,budget)
            offer=state["decision"]["final_offer"]
            assert offer["veto_requested"] and not offer["bilateral_protected"]
            assert offer["plateau_protected"]==protected and ((state["fun"]-minimum)/scale<=.001)==protected
            a,b=(offer["plateau_features"][j] for j in (0,3))
            flats=(a[5],b[5]);spans=(a[11],b[11])
            if min(flats)<0: reason="unavailable"
            elif max(flats)>0: reason="nonflat"
            else:
                length=min(spans)
                band=next((f"below_{v}" for v in (1,2,4,8,16) if length<v),"at_least_16")
                extent_hist[band]+=1
                reason="rescued" if length>=4 else "both_flat_short"
            assert (reason=="rescued")==protected
            reasons[reason]+=1
            if reason not in first:
                first[reason]=dict(panel=name,center=idx,cell=col,normalized_flatness=flats,spans_in_half_widths=spans,
                                   native=state["decision"]["native"],v=offer["curvature_pick"],
                                   paid_prefix_sha256=state["decision"]["prefix_sha256"])
    return reasons,extent_hist,first


def run(data,workers):
    result={}
    for name in design.PANELS:
        expected=json.loads((data/(name+".json")).read_text())["groups"]["linear_well"]["strict"]
        ids=list(jobs(data/(name+".bin")))
        assert len(ids)==expected["remaining_before"]
        count,spans=Counter(),Counter()
        first={}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks=[ids[i:i+192] for i in range(0,len(ids),192)]
            for ct,ht,examples in pool.map(batch,repeat(data),repeat(name),chunks):
                count.update(ct);spans.update(ht)
                for k,item in examples.items(): first.setdefault(k,item)
        assert sum(count.values())==len(ids) and count["rescued"]==expected["additional_recovered"]
        result[name]=dict(cases=len(ids),public_calls=256*len(ids),reasons={k:count[k] for k in REASONS},
                          shorter_flat_span_histogram=dict(sorted(spans.items())),first_example_by_reason=first)
        print(name,result[name]["reasons"],flush=True)
    write_json(data/"residuals.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("--workers",type=int,default=7)
    args=p.parse_args();run(args.data,args.workers)
