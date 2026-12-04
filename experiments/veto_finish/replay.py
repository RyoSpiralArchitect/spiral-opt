"""Reconstruct each physical center commitment from nine independent public solver calls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
from pathlib import Path
import struct

from experiments.affine_finish.common import sha, write_json
from experiments.affine_finish.solver import PAIR, canonical
from experiments.local_ripple import replay as prior
from experiments.three_valleys import design as base, prepare
from experiments.veto_finish import design, geometry, lock, run_locked

TAG = b"spiral-opt/veto-finish/block/v1\0"


def public_case(block, cell):
    original, ledger, _, info = prior.public_case(block,cell)
    flags, valleys = struct.unpack("<HB",original)
    family,width,budget = cell
    obj,bounds,_,_ = base.make_case(block,family,width)
    result, raw = prior.base.recorded(run_locked,obj,bounds,budget)
    decision = result["decision"]
    offer = decision["final_offer"]
    assert offer["selection_sha256"] == lock.SELECTION_SHA256 and offer["curvature_pick"] == info["chosen"]
    end = 16*budget
    native = ledger[:end] if not flags&64 else ledger[:end-64]+ledger[end:end+64]
    v = native[:-16]+ledger[end+64:end+80]
    eligible = bool(flags&2048 and flags&512)
    values = None
    veto = False
    if eligible:
        values = geometry.features(dict(PAIR.iter_unpack(native[:-16])), info["native"], info["v"])
        veto = geometry.accepts(lock.TERMS,values)
        assert values == tuple(offer["features"])
    else:
        assert offer["features"] is None
    assert offer["veto"]==veto
    assert raw == (v if flags&1024 and not veto else native)
    assert decision["prefix_sha256"]==hashlib.sha256(raw[:-16]).hexdigest()
    choice = hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+canonical(decision)).digest()
    assert choice.hex()==result["decision_sha256"]
    trace = hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+hashlib.sha256(raw).digest()+choice).digest()
    assert trace.hex()==result["trace_sha256"]
    code = struct.pack("<HB",flags|(int(veto)<<14),valleys)
    info = dict(info, veto=veto, veto_features=dict(zip(geometry.METRICS,values,strict=True)) if eligible else None,
                final_pick=decision["picked"], final_gap=info["gaps"]["native" if veto else "local"],
                veto_trace_sha256=trace.hex())
    return code, ledger + code + (struct.pack(">6d",*values) if eligible else b""), trace, info


def center(data,name,index,example_cell=None):
    domain = name.split("-")[0]
    cells = base.cells(domain)
    with (data/(name+".params")).open("rb") as f:
        f.seek(index*prepare.PARAM.size)
        params = f.read(prepare.PARAM.size)
    stride = 3*len(cells)+32
    with (data/(name+".bin")).open("rb") as f:
        f.seek(index*stride)
        record = f.read(stride)
    block = prepare.unpack_block(prepare.PARAM.unpack(params),domain)
    physical = hashlib.sha256(TAG+bytes.fromhex(lock.SELECTION_SHA256)+domain.encode()+b"\0"+struct.pack("<Q",index)+params)
    traces = hashlib.sha256(struct.pack("<Q",index))
    example = None
    for j,cell in enumerate(cells):
        code, events, trace, info = public_case(block,cell)
        if record[3*j:3*j+3] != code:
            raise ValueError(f"decision mismatch at {name}/{index}/{j}")
        physical.update(events)
        traces.update(trace)
        if j==example_cell:
            example = dict(panel=name,center=index,cell=j,**info)
    if physical.digest() != record[-32:]:
        raise ValueError(f"physical hash mismatch at {name}/{index}")
    return traces.digest(),example


def replay(data,workers):
    selection = json.loads((data/"audit-blocks.json").read_text())
    requests = json.loads((data/"example-ids.json").read_text())
    counts = {}
    for name,ids in selection.items():
        assert ids==sorted(set(ids)) and ids[0]==0 and ids[-1]==design.PANELS[name][0]-1
        n = len(ids)*len(base.cells(name.split("-")[0]))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            traces = hashlib.sha256(b"".join(t for t,_ in pool.map(center,repeat(data),repeat(name),ids,chunksize=3)))
        counts[name]=dict(centers=len(ids),cases=n,public_arm_runs=9*n,public_calls=9*384*n,
                          ordered_traces_sha256=traces.hexdigest())
        print(name,n,flush=True)
    examples = {label:center(data,*cell)[1] for label,cell in requests.items()}
    write_json(data/"replay.json",counts)
    write_json(data/"examples.json",examples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--one",nargs=2,metavar=("PANEL","CENTER"))
    args=p.parse_args()
    if args.one:
        print(center(args.data,args.one[0],int(args.one[1]))[0].hex())
    else:
        replay(args.data,args.workers)
