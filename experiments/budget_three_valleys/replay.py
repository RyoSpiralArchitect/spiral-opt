"""Replay all seven public solvers and independently reconstruct the candidate's paid trajectory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
from pathlib import Path
import struct

from experiments import budget_three_valleys as policy, flank_height, three_valleys
from experiments.affine_finish.common import write_json
from experiments.affine_finish.solver import canonical
from experiments.budget_three_valleys.design import PANELS
from experiments.three_valleys import design, prepare, replay as reference


def digest(data):
    return hashlib.sha256(data).hexdigest()


def new_case(block, cell):
    code, ledger = reference.replay_case(block, cell)
    family, width, budget = cell
    flags, count = struct.unpack("<HB",code)
    t2 = ledger[:16*budget]
    t4 = t2[:-64]+ledger[16*budget:16*budget+64]
    native = t4 if flags&64 else t2
    v = native[:-16]+ledger[16*budget+64:16*budget+80]
    use_three = budget==512
    vote = bool(flags & (256 if use_three else 128))
    expected = v if vote else native
    obj, bounds, _, _ = design.make_case(block,family,width)
    result, paid = reference.recorded(policy.run_locked,obj,bounds,budget)
    decision = result["decision"]
    assert paid==expected and decision["policy"]==policy.LOCKED_RULE and decision["budget"]==budget
    selected = three_valleys.LOCKED_RULE if use_three else flank_height.LOCKED_RULE
    child = dict(decision)
    assert child.pop("selected_policy")==selected
    child_hash = child.pop("selected_decision_sha256")
    child["policy"]=selected
    assert child_hash==digest(b"spiral-opt/affine-finish/choice/v1\0"+canonical(child))
    assert child["prefix_sha256"]==digest(paid[:-16]) and child["picked"]==struct.unpack(">dd",paid[-16:])[0]
    if use_three and child["valley"] is not None:
        assert child["valley"]["valleys"]==count
    eval_hash = hashlib.sha256(paid).digest()
    assert result["selected_trace_sha256"]==digest(b"spiral-opt/affine-finish/run/v1\0"+eval_hash+bytes.fromhex(child_hash))
    d = hashlib.sha256(b"spiral-opt/budget-three-valleys/decision/v1\0"+canonical(decision)).digest()
    assert result["decision_sha256"]==d.hex()
    trace=hashlib.sha256(b"spiral-opt/budget-three-valleys/trace/v1\0"+eval_hash+d).digest()
    assert result["trace_sha256"]==trace.hex()
    return code, ledger, trace


def one(data,name,idx):
    domain=name.split("-")[0]
    cells=design.cells(domain)
    stride=3*len(cells)+32
    with (data/(name+".params")).open("rb") as stream:
        stream.seek(idx*prepare.PARAM.size)
        params=stream.read(prepare.PARAM.size)
    with (data/(name+".bin")).open("rb") as stream:
        stream.seek(idx*stride)
        row=stream.read(stride)
    block=prepare.unpack_block(prepare.PARAM.unpack(params),domain)
    base=hashlib.sha256(reference.TAG+domain.encode()+b"\0"+struct.pack("<Q",idx)+params)
    routes=hashlib.sha256(b"spiral-opt/budget-three-valleys/replayed-traces/v1\0"+name.encode()+b"\0"+struct.pack("<Q",idx))
    for j,cell in enumerate(cells):
        code,history,trace=new_case(block,cell)
        if row[3*j:3*j+3]!=code:
            raise ValueError(f"recorded outcomes differ at {name} {idx} {cell}")
        base.update(history)
        routes.update(trace)
    if base.digest()!=row[-32:]:
        raise ValueError(f"physical history differs at {name} {idx}")
    return routes.digest()


def replay(data, workers):
    blocks=json.loads((data/"audit-blocks.json").read_text())
    results={}
    for name in PANELS:
        ids=blocks[name]
        n=PANELS[name][0]
        assert ids==sorted(set(ids)) and min(ids)==0 and max(ids)==n-1
        with ProcessPoolExecutor(max_workers=workers) as pool:
            root=digest(b"".join(pool.map(one,repeat(data),repeat(name),ids,chunksize=3)))
        count=len(ids)*len(design.cells(name.split("-")[0]))
        results[name]=dict(centers=len(ids),cases=count,public_arm_runs=7*count,
                           public_objective_calls=7*count*384,selected_trace_commitment=root,
                           centers_sha256=digest(canonical(ids)))
        print(name,count,flush=True)
    write_json(data/"replay.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--workers",type=int,default=16)
    p.add_argument("--one",nargs=2,metavar=("PANEL","ID"))
    args=p.parse_args()
    if args.one:
        print(one(args.data,args.one[0],int(args.one[1])).hex())
    else:
        replay(args.data,args.workers)
