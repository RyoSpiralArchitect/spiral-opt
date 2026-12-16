"""Rebuild sampled native commitments and replay every selected switch with the public APIs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct
from types import FunctionType, SimpleNamespace

from experiments.affine_finish.common import sha, write_json
from experiments.affine_finish.solver import PAIR
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.measured_v import geometry
from experiments.three_valleys.prepare import PARAM
from experiments.turnback_v import reference as previous
from experiments.offset_v import RESULTS, design, incumbent, layout, ledger, run, transfer

LOCK = json.loads((RESULTS/"selection.json").read_text())["diagnostic"]
# The previous callback reconstruction includes the slot identifier in its trace.
EXTENDED = SimpleNamespace(CELLS=layout.CELLS+design.OFF_GRID,objective=layout.objective)
original = FunctionType(previous.case.__code__,vars(previous)|{"design":EXTENDED},
                        argdefs=previous.case.__defaults__)


def sample(job):
    idx,raw,stress,extended = job
    params = PARAM.unpack(raw)
    prior = sha256(b"spiral-opt/turnback-v/center/v1\0"+raw)
    current = sha256(b"spiral-opt/offset-v/center/v1\0")
    totals,rows = [],bytearray()
    for s,(tick,f,w,r) in enumerate(design.OFF_GRID if stress else layout.CELLS):
        slot = 54+s if stress else s
        blob,counts,_,_ = original(raw,idx,slot)
        prior.update(blob)
        fn = layout.objective(params,f,w,r)
        result,trace = measured(transfer.run,"union",fn,tick/8) if extended else measured(run,LOCK,fn,tick/8)
        d = result["decision"]
        depth = shape(params[0],r)[1]
        nt = blob[11:11+4096]
        vt = nt[:-16]+blob[11+4096:11+4096+16]
        inherited = d["inherited"]
        pt = vt if inherited or blob[5] else nt
        assert d["planned"] == PAIR.unpack(pt[-16:])[0]
        assert trace == (vt if d["changed"] else pt)
        assert not (inherited and d["changed"])
        pg = min(y for _,y in PAIR.iter_unpack(pt))+depth
        vg = min(y for _,y in PAIR.iter_unpack(vt))+depth
        pc,vc = ledger.grade(pg),ledger.grade(vg)
        assert vc==blob[2] and pc==(vc if inherited else blob[1])
        assert result["fun"]+depth==(vg if d["changed"] else pg)
        curved = bool(blob[11+257*16])
        eligible = d["evidence"] is not None
        current.update(bytes([inherited,eligible]))
        if eligible:
            row = ledger.encode(idx,s,pc,vc,d["evidence"],pg,vg)
            rows.extend(row)
            current.update(row)
        totals.extend([int(pc==k) for k in range(4)]+
                      [int(curved and pc<2<=vc),int(eligible),counts[6],int(inherited)])
    current.update(prior.digest())
    return current.digest(),totals,rows


def samples(folder,params,panel,workers):
    stress = panel.startswith("stress")
    slots = 18 if stress else 54
    group = ledger.group(slots)
    groups = (folder/(panel+".groups")).read_bytes()
    assert len(groups)%group.size==0
    records = []
    with params.open("rb") as fp,(folder/(panel+".rows")).open("rb") as rows,ProcessPoolExecutor(workers) as pool:
        for index in (0,len(groups)//group.size-1):
            start = index*256
            fp.seek(start*PARAM.size)
            jobs = [(i,fp.read(PARAM.size),stress,panel in transfer.PANELS) for i in range(start,start+256)]
            h = sha256(b"spiral-opt/offset-v/group/v1\0"+panel.encode()+b"\0"+struct.pack("<Q",start))
            totals = [0]*(slots*8)
            details = bytearray()
            for digest,counts,record in pool.map(sample,jobs,chunksize=4):
                h.update(digest)
                totals = [a+b for a,b in zip(totals,counts,strict=True)]
                details.extend(record)
            expected = groups[index*group.size:(index+1)*group.size]
            assert group.pack(h.digest(),*totals)==expected,(panel,index,h.hexdigest(),expected[:32].hex())
            if index:
                rows.seek(-len(details),2)
            assert rows.read(len(details))==details
            records.append(dict(group=index,sha256=h.hexdigest(),eligible=len(details)//ledger.RAW.size))
    cases = len(records)*256*slots
    return dict(groups=records,cases=cases,public_runs=5*cases,callback_calls=5*256*cases)


def change(job):
    raw,record,stress,extended = job
    i,s,pc,vc,*_ = ledger.RAW.unpack(record)
    p = PARAM.unpack(raw)
    t,f,w,r = (design.OFF_GRID if stress else layout.CELLS)[s]
    fn = layout.objective(p,f,w,r)
    parent,a = measured(incumbent.run,1478,fn,t/8)
    actual,b = measured(transfer.run,"union",fn,t/8) if extended else measured(run,LOCK,fn,t/8)
    d = actual["decision"]
    assert a[:-16]==b[:-16] and a[-16:]!=b[-16:]
    assert not parent["decision"]["changed"] and not d["inherited"] and d["changed"]
    assert d["planned"]==parent["observations"][-1][0]
    assert actual["observations"][-1][0]==parent["decision"]["previous"]["offer"]["vertex"]
    depth = shape(p[0],r)[1]
    pg,vg = parent["fun"]+depth,actual["fun"]+depth
    assert (pc,vc)==(ledger.grade(pg),ledger.grade(vg))
    assert record==ledger.encode(i,s,pc,vc,d["evidence"],pg,vg)
    digest = sha256(record+raw+bytes.fromhex(parent["trace_sha256"])+bytes.fromhex(actual["trace_sha256"])).digest()
    pre = parent["observations"][:254]
    x,y = parent["observations"][254]
    g = geometry.offer(pre,(-16.,16.),float("nan"))
    assert g and g["probe"]!=x
    example = dict(center=i,slot=s,bottom=g["bottom"],low=g["y"],first_v=g["probe"],x255=x,y255=y,
                   planned=d["planned"],final_x=d["final_point"],parent_gap=pg,vertex_gap=vg,
                   observed=d["evidence"],trace_sha256=actual["trace_sha256"])
    return digest,example


def changes(folder,params,panel,workers):
    rows = (folder/(panel+".picked")).read_bytes()
    assert len(rows)%ledger.RAW.size==0
    n = len(rows)//ledger.RAW.size
    stress = panel.startswith("stress")
    h = sha256(b"spiral-opt/offset-v/changes/v1\0"+panel.encode()+b"\0")
    examples = {}
    counts = dict(improved=0,unimproved=0)
    with params.open("rb") as fp,ProcessPoolExecutor(workers) as pool:
        def jobs():
            for pos in range(0,len(rows),ledger.RAW.size):
                row = rows[pos:pos+ledger.RAW.size]
                i = struct.unpack_from("<I",row)[0]
                fp.seek(i*PARAM.size)
                yield fp.read(PARAM.size),row,stress,panel in transfer.PANELS
        for digest,ex in pool.map(change,jobs(),chunksize=32):
            h.update(digest)
            category = "improved" if ex["observed"]["improved"] else "unimproved"
            counts[category] += 1
            if ex["parent_gap"]>.001>=ex["vertex_gap"]:
                examples.setdefault(category+"_gain",ex)
                if (stress or ex["slot"] in layout.DEPTH) and ex["observed"]["distance"]>.25:
                    examples.setdefault("far_"+category+"_gain",ex)
            if ex["parent_gap"]<ex["vertex_gap"]:
                examples.setdefault("worse",ex)
            for name,tol in (("coarse",.01),("strict",.001),("ultra",1e-8)):
                if ex["parent_gap"]<=tol<ex["vertex_gap"]:
                    examples.setdefault(name+"_lost",ex)
    assert sum(counts.values())==n
    return dict(cases=n,public_runs=2*n,callback_calls=2*256*n,
                ordered_sha256=h.hexdigest(),counts=counts,examples=examples)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("params",type=Path)
    p.add_argument("panel")
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--changes",action="store_true")
    a = p.parse_args()
    result = (changes if a.changes else samples)(a.folder,a.params,a.panel,a.workers)
    write_json(a.out,result)
    print(a.panel,result["cases"],result["callback_calls"],flush=True)
