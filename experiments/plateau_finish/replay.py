"""Reconstruct ordered groups from six separate public 256-call optimizer runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
from pathlib import Path
import struct
from experiments import bilateral_finish
from experiments.affine_finish.common import gap,write_json
from experiments.affine_finish.solver import canonical
from experiments.bilateral_finish import replay as old
from experiments.plateau_finish import design,geometry,lock,run_locked
from experiments.three_valleys.prepare import PARAM,unpack_block
from experiments.three_valleys.replay import PAIR,recorded

STRIDE=464


def header(kind,name,first):
    return ("spiral-opt/plateau/"+kind+"/v1").encode()+b"\0"+bytes.fromhex(lock.SELECTION_SHA256)+name.encode()+b"\0"+struct.pack("<Q",first)


def public_case(block,cell,example=False):
    code,events,digest,info=old.public_case(block,cell,example)
    family,width,budget=cell
    obj,bounds,minimum,scale=design.objective(block,family,width)
    state,raw=recorded(run_locked,obj,bounds,budget)
    native=events[:budget*16]
    v=native[:-16]+events[budget*16:budget*16+16]
    assert raw[:-16]==native[:-16]
    decision=state["decision"]
    e=decision["final_offer"]
    assert e["selection_sha256"]==lock.SELECTION_SHA256 and e["bilateral_selection_sha256"]==bilateral_finish.lock.SELECTION_SHA256
    assert e["veto_requested"]==bool(code&64) and e["bilateral_protected"]==bool(code&128)
    assert e["curvature_pick"]==PAIR.unpack((v if code&32 else native)[-16:])[0] or (e["curvature_pick"] is None and v==native)
    eligible=(code&192)==64
    keep=e["plateau_protected"]
    features=None
    if eligible:
        features=geometry.features(dict(PAIR.iter_unpack(raw[:-16])),PAIR.unpack(v[-16:])[0])
        assert features==e["plateau_features"] and geometry.accepts(lock.RULE,features)==keep
    else:
        assert not keep and e["plateau_features"] is None
    use_v=bool(code&32) and (not code&64 or bool(code&128) or keep)
    assert raw==(v if use_v else native)
    assert decision["prefix_sha256"]==hashlib.sha256(raw[:-16]).hexdigest()
    ch=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+canonical(decision)).digest()
    trace=hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+hashlib.sha256(raw).digest()+ch).digest()
    assert ch.hex()==state["decision_sha256"] and trace.hex()==state["trace_sha256"]
    events.extend(bytes((keep,)))
    if eligible:
        events.extend(struct.pack(">102d",*(x for row in features for x in row)))
    if example:
        info.update(plateau_protected=keep,eligible=eligible,plateau_wings=[dict(flatness=r[5],observed_half_widths=r[11])
                        for r in (features[0],features[3])] if features else None)
        info["gaps"]["plateau"]=gap(state["fun"],minimum,scale)
    return code,keep,events,hashlib.sha256(digest+trace).digest(),info


def group(data,name,number,requests=()):
    first=64*number
    with (data/(name+".bin")).open("rb") as f:
        f.seek(number*STRIDE); expected=f.read(STRIDE)
    with (data/(name+".params")).open("rb") as f:
        f.seek(first*PARAM.size); packed=f.read(64*PARAM.size)
    assert len(expected)==STRIDE and len(packed)==64*PARAM.size
    physical=hashlib.sha256(header("group",name,first))
    traces=hashlib.sha256()
    examples={}
    for i,row in enumerate(PARAM.iter_unpack(packed)):
        idx=first+i
        block=unpack_block(row,"familiar")
        center=hashlib.sha256(header("center",name,idx)+PARAM.pack(*row))
        for j,cell in enumerate(design.CELLS):
            labels=[label for label,k,c in requests if idx==k and j==c]
            code,keep,events,trace,info=public_case(block,cell,bool(labels))
            bit=6*i+j
            if code!=expected[bit] or keep!=((expected[384+bit//8]>>(bit%8))&1):
                raise ValueError(f"choice mismatch {name}/{idx}/{j}")
            traces.update(trace); center.update(events)
            for label in labels: examples[label]=dict(panel=name,center=idx,cell=j,**info)
        physical.update(center.digest())
    if physical.digest()!=expected[-32:]:
        raise ValueError(f"paid history or evidence mismatch in {name}/{number}")
    return traces.digest(),examples


def replay(data,workers):
    plan=json.loads((data/"audit-groups.json").read_text())
    ids=json.loads((data/"example-ids.json").read_text())
    reports,examples={},{}
    for panel,groups in plan.items():
        requests=[(label,k,c) for label,(name,k,c) in ids.items() if name==panel]
        assert groups==sorted(set(groups)) and groups[0]==0 and groups[-1]==design.PANELS[panel][0]//64-1
        ordered=hashlib.sha256()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for trace,ex in pool.map(group,repeat(data),repeat(panel),groups,repeat(requests),chunksize=1):
                ordered.update(trace); examples.update(ex)
        cases=len(groups)*384
        reports[panel]=dict(groups=len(groups),centers=len(groups)*64,cases=cases,public_runs=6*cases,
                            physical_calls=6*256*cases,ordered_traces_sha256=ordered.hexdigest())
        print(panel,len(groups),flush=True)
    assert set(examples)==set(ids)
    write_json(data/"replay.json",reports)
    write_json(data/"examples.json",examples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--one",nargs=2,metavar=("PANEL","GROUP"))
    p.add_argument("--workers",type=int,default=9)
    args=p.parse_args()
    if args.one: print(group(args.data,args.one[0],int(args.one[1]))[0].hex())
    else: replay(args.data,args.workers)
