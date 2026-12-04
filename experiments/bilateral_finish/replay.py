"""Replay group commitments and illustrate actual decisions using the five standalone public callbacks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
from pathlib import Path
import struct
from experiments import affine_finish, bilateral_finish, gate_correction, local_ripple, veto_finish
from experiments.affine_finish.common import gap, write_json
from experiments.affine_finish.solver import canonical
from experiments.bilateral_finish import design, geometry, lock
from experiments.three_valleys.prepare import PARAM, unpack_block
from experiments.three_valleys.replay import PAIR, recorded

ENTRIES=(gate_correction,affine_finish,local_ripple,veto_finish,bilateral_finish)
STRIDE=416


def header(kind,panel,index):
    return (f"spiral-opt/bilateral/{kind}/v1".encode()+b"\0"+bytes.fromhex(lock.SELECTION_SHA256)
            +panel.encode()+b"\0"+struct.pack("<Q",index))


def public_case(block,cell,example=False):
    family,width,budget=cell
    obj,bounds,minimum,scale=design.objective(block,family,width)
    states,raws=zip(*(recorded(module.run_locked,obj,bounds,budget) for module in ENTRIES),strict=True)
    parent,v,c,j,r=raws
    assert all(raw[:-16]==parent[:-16] for raw in raws)
    k=states[0]["chosen_cutoff"]
    assert k in (2,4) and all(s["chosen_cutoff"]==k for s in states)
    shape=states[2]["decision"]["valley"]
    h=bool(shape and ((shape["edge_height"]<=.97 and shape["outer_strength"]<=.75)
                      or (shape["radius"]>=.45 and shape["across"]>=.8)))
    count=shape["valleys"] if shape else 0
    check=not h and count>=3
    reopened=bool(shape and shape["local_atom_mask"])
    distinct=parent[-16:]!=v[-16:]
    c_vote=h or reopened
    assert c==(v if c_vote else parent) and (not reopened or check)
    original=states[3]["decision"]["final_offer"]
    offer=states[4]["decision"]["final_offer"]
    assert original["selection_sha256"]==offer["veto_selection_sha256"]==veto_finish.lock.SELECTION_SHA256
    assert original["features"]==offer["veto_features"] and original["curvature_pick"]==offer["curvature_pick"]
    veto=offer["veto_requested"]
    keep=offer["retain_v"]
    assert veto==original["veto"] and (not veto or (reopened and distinct)) and (not keep or veto)
    assert j==(parent if veto else c) and r==(v if keep else j)
    gaps=[gap(s["fun"],minimum,scale) for s in states]
    pc,vc=[int(x<=.01)+int(x<=.001) for x in gaps[:2]]
    code=pc|(vc<<2)|(distinct<<4)|(c_vote<<5)|(veto<<6)|(keep<<7)
    events=bytearray(parent+v[-16:]+bytes((code,k,count,h,check,reopened)))
    if check:
        assert reopened==(shape["local_features"][3]>=64.)
        events.extend(struct.pack(">4d",*shape["local_features"]))
    if reopened and distinct:
        assert veto==veto_finish.geometry.accepts(veto_finish.lock.TERMS,original["features"])
        events.extend(struct.pack(">6d",*original["features"]))
    if veto:
        points=dict(PAIR.iter_unpack(parent[:-16]))
        flanks=geometry.evidence(points,PAIR.unpack(v[-16:])[0])
        assert flanks==offer["bilateral_features"] and keep==geometry.retains(lock.RULE,flanks)
        events.extend(struct.pack(">16d",*(x for pair in flanks for x in pair)))
    digest=hashlib.sha256()
    for i,(s,raw) in enumerate(zip(states,raws,strict=True)):
        if i>=2:
            decision=s["decision"]
            assert decision["prefix_sha256"]==hashlib.sha256(raw[:-16]).hexdigest()
            d=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+canonical(decision)).digest()
            assert d.hex()==s["decision_sha256"]
            trace=hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+hashlib.sha256(raw).digest()+d)
            assert trace.hexdigest()==s["trace_sha256"]
        digest.update(bytes.fromhex(s["trace_sha256"]))
    info=None
    if example:
        info=dict(family=family,width=width,calls=budget,cutoff=k,valleys=count,retained_v=keep,veto_requested=veto,
                  native=PAIR.unpack(parent[-16:])[0],v=PAIR.unpack(v[-16:])[0],
                  apex_agreement=list(offer["bilateral_features"][3]) if veto else None,
                  paid_prefix_sha256=hashlib.sha256(parent[:-16]).hexdigest(),gaps=dict(zip(design.ROLES,gaps,strict=True)))
    return code,events,digest.digest(),info


def group(data,panel,number,requests=()):
    first=number*design.GROUP_SIZE
    with (data/(panel+".params")).open("rb") as f:
        f.seek(first*PARAM.size)
        params=f.read(design.GROUP_SIZE*PARAM.size)
    with (data/(panel+".bin")).open("rb") as f:
        f.seek(number*STRIDE)
        raw=f.read(STRIDE)
    assert len(params)==64*PARAM.size and len(raw)==STRIDE
    physical=hashlib.sha256(header("group",panel,first))
    traces=hashlib.sha256()
    examples={}
    for i,row in enumerate(PARAM.iter_unpack(params)):
        index=first+i
        center=hashlib.sha256(header("center",panel,index)+PARAM.pack(*row))
        block=unpack_block(row,"familiar")
        for j,cell in enumerate(design.CELLS):
            labels=[label for label,idx,col in requests if idx==index and col==j]
            code,events,trace,info=public_case(block,cell,bool(labels))
            if code!=raw[6*i+j]:
                raise ValueError(f"decision mismatch {panel}/{index}/{j}: {code}, expected {raw[6*i+j]}")
            center.update(events)
            traces.update(trace)
            for label in labels:
                examples[label]=dict(panel=panel,center=index,cell=j,**info)
        physical.update(center.digest())
    if physical.digest()!=raw[-32:]:
        raise ValueError(f"paid histories or evidence differ in {panel} group {number}")
    return traces.digest(),examples


def run(data,workers):
    groups=json.loads((data/"audit-groups.json").read_text())
    requests=json.loads((data/"example-ids.json").read_text())
    counts,examples={},{}
    for name,ids in groups.items():
        assert ids==sorted(set(ids)) and ids[0]==0 and ids[-1]==design.PANELS[name][0]//64-1
        req=[(label,idx,j) for label,(panel,idx,j) in requests.items() if name==panel]
        digest=hashlib.sha256()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for traces,ex in pool.map(group,repeat(data),repeat(name),ids,repeat(req),chunksize=1):
                digest.update(traces)
                examples.update(ex)
        cases=384*len(ids)
        counts[name]=dict(groups=len(ids),centers=64*len(ids),cases=cases,standalone_runs=5*cases,
                          public_objective_calls=5*256*cases,ordered_traces_sha256=digest.hexdigest())
        print(name,len(ids),cases,flush=True)
    assert set(examples)==set(requests)
    write_json(data/"replay.json",counts)
    write_json(data/"examples.json",examples)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--one",nargs=2,metavar=("PANEL","GROUP"))
    args=parser.parse_args()
    if args.one:
        print(group(args.data,args.one[0],int(args.one[1]))[0].hex())
    else:
        run(args.data,args.workers)
