"""Replay the exact seven public optimizer entry points and verify the extended group hash."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
from itertools import repeat
import json
from pathlib import Path
import struct
from experiments import plateau_finish
from experiments.affine_finish.common import gap,write_json
from experiments.affine_finish.solver import canonical
from experiments.plateau_finish import replay as prior
from experiments.short_flank import design,geometry,lock,run_locked
from experiments.three_valleys.prepare import PARAM,unpack_block
from experiments.three_valleys.replay import PAIR,recorded

STRIDE=848


def header(kind,name,first):
    return ("spiral-opt/short-flank/"+kind+"/v1").encode()+b"\0"+bytes.fromhex(lock.SELECTION_SHA256)+name.encode()+b"\0"+struct.pack("<Q",first)


def public_case(block,cell,example=False):
    code,old_keep,events,old_trace,info=prior.public_case(block,cell,example)
    f,w,k=cell;obj,bounds,minimum,scale=design.objective(block,f,w)
    s,raw=recorded(run_locked,obj,bounds,k)
    native=events[:k*16];v=native[:-16]+events[k*16:k*16+16]
    assert native[:-16]==raw[:-16]
    decision=s["decision"];e=decision["final_offer"];d=e["short_flank_depth"]
    assert e["selection_sha256"]==lock.SELECTION_SHA256 and e["plateau_selection_sha256"]==plateau_finish.lock.SELECTION_SHA256
    assert (e["plateau_protected"],e["bilateral_protected"],e["veto_requested"])==(old_keep,bool(code&128),bool(code&64))
    profile=None
    events.append(d)
    if (code&192)==64 and not old_keep:
        profile=geometry.profile(dict(PAIR.iter_unpack(native[:-16])),PAIR.unpack(v[-16:])[0],e["plateau_features"])
        assert e["short_flank_profile"]==asdict(profile) and d==geometry.decision(lock.RULE,profile)
        events.extend(struct.pack(">BB4d",profile.status,profile.long_side,profile.long_span,profile.short_span,profile.long_slope,profile.short_slope))
        if profile.status==4: events.extend(struct.pack(">96d",*(x for row in profile.runs for x in row)))
    else:
        assert e["short_flank_profile"] is None and d==0
    use_v=bool(code&32) and (not code&64 or bool(code&128) or old_keep or d>0)
    assert raw==(v if use_v else native) and decision["prefix_sha256"]==hashlib.sha256(raw[:-16]).hexdigest()
    ch=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+canonical(decision)).digest()
    trace=hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+hashlib.sha256(raw).digest()+ch).digest()
    assert ch.hex()==s["decision_sha256"] and trace.hex()==s["trace_sha256"]
    if example:
        info.update(short_flank_depth=d,anchor_status=geometry.STATUS[profile.status] if profile else None,
                    long_span=profile.long_span if profile else None,initial_short_span=profile.short_span if profile else None,
                    tested_short_span=profile.runs[lock.RULE.depth-1][0] if profile and profile.status==4 else None)
        info["gaps"]["short_flank"]=gap(s["fun"],minimum,scale)
    return code,old_keep,d,events,hashlib.sha256(old_trace+trace).digest(),info


def group(data,name,number,requests=(),single_file=None):
    first=64*number
    with (single_file or data/(name+".bin")).open("rb") as f:
        if not single_file: f.seek(number*STRIDE)
        expected=f.read(STRIDE)
    with (data/(name+".params")).open("rb") as f:
        f.seek(first*PARAM.size);params=f.read(64*PARAM.size)
    assert len(expected)==STRIDE and len(params)==64*PARAM.size
    physical=hashlib.sha256(header("group",name,first));traces=hashlib.sha256();examples={}
    for i,row in enumerate(PARAM.iter_unpack(params)):
        idx=first+i;block=unpack_block(row,"familiar")
        center=hashlib.sha256(header("center",name,idx)+PARAM.pack(*row))
        for j,cell in enumerate(design.CELLS):
            labels=[lab for lab,k,col in requests if k==idx and j==col]
            code,inc,depth,events,h,info=public_case(block,cell,bool(labels));pos=i*6+j
            if (code,inc,depth)!=(expected[pos],(expected[384+pos//8]>>(pos%8))&1,expected[432+pos]):
                raise ValueError(f"record differs at {name}/{idx}/{j}")
            center.update(events);traces.update(h)
            for lab in labels: examples[lab]=dict(panel=name,center=idx,cell=j,**info)
        physical.update(center.digest())
    if expected[-32:]!=physical.digest(): raise ValueError(f"group hash differs at {name}/{number}")
    return traces.digest(),examples


def replay(data,workers):
    plan=json.loads((data/"audit-groups.json").read_text());ids=json.loads((data/"example-ids.json").read_text())
    records,examples={},{}
    for panel,groups in plan.items():
        requests=[(lab,k,c) for lab,(p,k,c) in ids.items() if p==panel]
        assert groups==sorted(set(groups)) and groups[0]==0 and groups[-1]==design.PANELS[panel][0]//64-1
        ordered=hashlib.sha256()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for h,items in pool.map(group,repeat(data),repeat(panel),groups,repeat(requests),chunksize=1):
                ordered.update(h);examples.update(items)
        cases=len(groups)*384
        records[panel]=dict(groups=len(groups),centers=len(groups)*64,cases=cases,public_runs=7*cases,
                            physical_calls=7*256*cases,ordered_traces_sha256=ordered.hexdigest())
        print(panel,len(groups),flush=True)
    assert set(ids)==set(examples)
    write_json(data/"examples.json",examples);write_json(data/"replay.json",records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("--workers",type=int,default=10)
    p.add_argument("--one",nargs=2,metavar=("PANEL","GROUP"));p.add_argument("--single-file",type=Path)
    a=p.parse_args()
    if a.one: print(group(a.data,a.one[0],int(a.one[1]),single_file=a.single_file)[0].hex())
    else: replay(a.data,a.workers)
