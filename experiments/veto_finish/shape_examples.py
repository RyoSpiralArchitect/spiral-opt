"""Find the first strict change in each direction and replay the other floor at that same center."""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.affine_finish.common import gap, write_json
from experiments.affine_finish.solver import PAIR
from experiments.three_valleys import prepare,replay
from experiments.veto_finish import design, geometry, shapes


def extract(data,name):
    records=(data/(name+".bin")).read_bytes()
    params=(data/(name+".params")).read_bytes()
    examples={}
    for i in range(design.SHAPES[name][0]):
        for j,(family,width,budget) in enumerate(design.SHAPE_CELLS):
            code,flags=records[40*i+2*j:40*i+2*j+2]
            old,new=(code>>4)&3,(code>>6)&3
            if (old==2)==(new==2):
                continue
            key=family+("_saved" if new==2 else "_lost")
            if key in examples:
                continue
            param=params[104*i:104*(i+1)]
            assert (flags&2) and shapes.part((name,i,param))==records[40*i:40*(i+1)]
            block=prepare.unpack_block(prepare.PARAM.unpack(param),"familiar")
            pair={}
            for other in ("linear_well","quadratic_well"):
                obj,bounds,minimum,scale=design.shape_case(block,other,width)
                runs=[replay.recorded(s,obj,bounds,budget) for s in shapes.ARMS]
                parent,v,curvature,new_run=[r for r,_ in runs]
                x,y=PAIR.unpack(runs[0][1][-16:])
                vx,vy=PAIR.unpack(runs[1][1][-16:])
                offer=new_run["decision"]["final_offer"]
                local=sorted(PAIR.iter_unpack(runs[0][1][:-16]),key=lambda a:abs(a[0]-block["center"]))[:6]
                pair[other]=dict(native=[x,y],v=[vx,vy],curvature_pick=offer["curvature_pick"],new_pick=new_run["decision"]["picked"],
                    best_gap_curvature=gap(curvature["fun"],minimum,scale),best_gap_new=gap(new_run["fun"],minimum,scale),
                    veto=offer["veto"],features=dict(zip(geometry.METRICS,offer["features"])) if offer["features"] else None,
                    nearest_paid=sorted(local),prefix_sha256=hashlib.sha256(runs[0][1][:-16]).hexdigest(),
                    new_trace_sha256=new_run["trace_sha256"])
            examples[key]=dict(panel=name,index=i,cell=j,center=block["center"],width=width,pair=pair)
    return examples


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    out=p.parse_args().data
    write_json(out/"shape-examples.json",{name:extract(out,name) for name in design.SHAPES})
