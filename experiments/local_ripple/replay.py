"""Use eight public callbacks to reconstruct every measured field and the physical block digest."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
from pathlib import Path
import struct

from experiments import local_ripple as solver
from experiments.affine_finish.common import gap, write_json
from experiments.affine_finish.solver import canonical
from experiments.budget_three_valleys import replay as prior
from experiments.local_ripple import geometry, lock
from experiments.local_ripple.design import PANELS
from experiments.three_valleys import design, prepare, replay as base

TAG=b"spiral-opt/local-ripple/block/v1\0"


def public_case(block,cell):
    old_code,ledger,_=prior.new_case(block,cell)
    flags,count=struct.unpack("<HB",old_code)
    family,width,budget=cell
    obj,bounds,minimum,scale=design.make_case(block,family,width)
    result,raw=base.recorded(solver.run_locked,obj,bounds,budget)
    t2=ledger[:16*budget]
    t4=t2[:-64]+ledger[16*budget:16*budget+64]
    native=t4 if flags&64 else t2
    v=native[:-16]+ledger[16*budget+64:16*budget+80]
    h,g=bool(flags&128),bool(flags&256)
    checked=budget==256 and not h and g
    decision=result["decision"]
    shape=decision["valley"]
    data=b""
    if checked:
        assert raw[:-16]==native[:-16] and shape is not None and shape["valleys"]==count
        points=dict(base.PAIR.iter_unpack(native[:-16]))
        values=geometry.features(points,bounds,budget,lock.RADIUS)
        mask=geometry.mask((lock.RADIUS,lock.ATOMS),values)
        assert tuple(shape["local_features"])==values and mask==shape["local_atom_mask"]
        data=struct.pack(">4d",*values)
    else:
        mask=0
        values=None
        assert shape is None or (shape["local_features"] is None and shape["local_atom_mask"]==0)
    vote=g if budget==512 else h or bool(mask)
    assert (shape is None and not vote) or shape["use_v"]==vote
    expected=v if vote else native
    assert raw==expected and decision["prefix_sha256"]==prior.digest(raw[:-16])
    assert decision["policy"]==solver.LOCKED_RULE and decision["picked"]==base.PAIR.unpack(raw[-16:])[0]
    choice=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+canonical(decision)).digest()
    assert choice.hex()==result["decision_sha256"]
    trace=hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+hashlib.sha256(raw).digest()+choice).digest()
    assert trace.hex()==result["trace_sha256"]
    new_code=struct.pack("<HB",flags | int(vote)<<10 | mask<<11 | int(checked)<<13,count)
    gaps={name:gap(min(y for _,y in base.PAIR.iter_unpack(buf)),minimum,scale)
          for name,buf in (("native",native),("v",v),("local",raw))}
    info=dict(family=family,width=width,budget=budget,original_grid_spacing=(bounds[1]-bounds[0])/(budget-49),
              valleys=count,checked=checked,features=values,mask=mask,picked_v=vote,
              native=decision["native"],v=base.PAIR.unpack(v[-16:])[0],chosen=decision["picked"],
              gaps=gaps,prefix_sha256=decision["prefix_sha256"],trace_sha256=trace.hex())
    return new_code,ledger+new_code+data,trace,info


def center(data,name,idx,witness=None,example_cell=None):
    domain=name.split("-")[0]
    grid=design.cells(domain)
    stride=len(grid)*3+32
    with (data/(name+".params")).open("rb") as f:
        f.seek(idx*prepare.PARAM.size)
        params=f.read(prepare.PARAM.size)
    with (data/(name+".bin")).open("rb") as f:
        f.seek(idx*stride)
        record=f.read(stride)
    block=prepare.unpack_block(prepare.PARAM.unpack(params),domain)
    ledger=bytearray(TAG+bytes.fromhex(lock.SELECTION_SHA256)+domain.encode()+b"\0"+struct.pack("<Q",idx)+params)
    traces=hashlib.sha256(struct.pack("<Q",idx))
    example=None
    for j,cell in enumerate(grid):
        code,events,trace,info=public_case(block,cell)
        if record[j*3:j*3+3]!=code:
            raise ValueError(f"case decision mismatch {name}/{idx}/{cell}: {record[j*3:j*3+3].hex()} vs {code.hex()}")
        ledger.extend(events)
        traces.update(trace)
        if example_cell==j:
            example=dict(panel=name,center=idx,cell=j,**info)
    if witness:
        Path(witness).write_bytes(ledger)
    if hashlib.sha256(ledger).digest()!=record[-32:]:
        raise ValueError(f"physical commitment differs at {name}/{idx}")
    return traces.digest(),example


def replay(data,workers):
    panels=json.loads((data/"audit-blocks.json").read_text())
    result={}
    for name in PANELS:
        ids=panels[name]
        assert ids==sorted(set(ids)) and ids[0]==0 and ids[-1]==PANELS[name][0]-1
        with ProcessPoolExecutor(max_workers=workers) as pool:
            traces=hashlib.sha256(b"".join(x for x,_ in pool.map(center,repeat(data),repeat(name),ids,chunksize=4)))
        n=len(ids)*len(design.cells(name.split("-")[0]))
        result[name]=dict(centers=len(ids),cases=n,public_arm_runs=8*n,public_objective_calls=8*n*384,
                          trace_digest=traces.hexdigest(),centers_sha256=prior.digest(canonical(ids)))
        print(name,n,flush=True)
    write_json(data/"replay.json",result)
    requests=json.loads((data/"example-ids.json").read_text())
    examples={label:center(data,name,i,example_cell=j)[1] for label,(name,i,j) in requests.items()}
    write_json(data/"examples.json",examples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--one",nargs=2,metavar=("PANEL","ID"))
    p.add_argument("--witness",type=Path)
    args=p.parse_args()
    if args.one:
        print(center(args.data,args.one[0],int(args.one[1]),args.witness)[0].hex())
    else:
        replay(args.data,args.workers)
