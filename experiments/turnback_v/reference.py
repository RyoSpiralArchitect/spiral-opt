"""Reconstruct complete binary commitments with independent public callbacks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct

from experiments import valley_scale, flank_reopen
from experiments.affine_finish.common import write_json
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.three_valleys.prepare import PARAM
from experiments.turnback_v import HERE, design, ledger, run

DETAIL = struct.Struct("<IBBBB6d")
LOCK = json.loads((HERE/"results/guard-selection.json").read_text())["diagnostic"]


def case(raw, center, slot, check_base=False):
    params = PARAM.unpack(raw)
    tick, family, width, regime = design.CELLS[slot]
    fn = design.objective(params, family, width, regime)
    phase = tick/8
    native, nt = measured(valley_scale.run, "native", fn, phase)
    vertex, vt = measured(valley_scale.run, "v", fn, phase)
    parent, pt = measured(flank_reopen.run, 119, fn, phase)
    selected, st = measured(run, LOCK, fn, phase)
    assert nt[:-16] == vt[:-16] == pt[:-16] == st[:-16]
    d, policy = parent["decision"], selected["decision"]
    assert pt == (vt if d["use_v"] else nt)
    assert policy["planned"] == parent["observations"][-1][0]
    assert st == (vt if policy["changed"] else pt)
    depth = shape(params[0], regime)[1]
    pg, vg = parent["fun"] + depth, vertex["fun"] + depth
    pc, vc = ledger.grade(pg), ledger.grade(vg)
    curved = d["offer"]["curvature"]
    different = native["observations"][-1][0] != vertex["observations"][-1][0]
    projection = d["status"] == 4 and not d["use_v"]
    g = policy["evidence"]
    head = struct.pack("<7BI", slot, pc, vc, d["flags"], d["status"], d["use_v"], projection, d["bits"])
    trace = head + nt + vt[-16:] + bytes([curved, g is not None])
    counts = [int(pc == k) for k in range(4)] + [int(curved and pc < 2 <= vc), int(g is not None), int(different)]
    row = b""
    example = None
    if g is not None:
        z = g["contrast"]
        row = ledger.record(center, slot, pc, vc, g, pg, vg) + struct.pack("<d", -1. if z is None else z)
        window = -1./6. <= g["response"] <= -1./6. + 14./8192.
        assert policy["changed"] == (window and z is not None and abs(z-(1./6.+1./128.)) <= 6./1024.)
        if check_base:
            base, bt = measured(run, "response", fn, phase)
            assert window and base["decision"]["changed"] and bt == vt
            example = dict(center=center, slot=slot, response=g["response"], contrast=z,
                           changed=policy["changed"], parent_gap=pg, vertex_gap=vg,
                           parent_x=parent["observations"][-1][0], vertex_x=vertex["observations"][-1][0],
                           selected_gap=selected["fun"]+depth, trace_sha256=selected["trace_sha256"])
    return trace+row, counts, row, example


def center_record(job):
    idx, raw = job
    h = hashlib.sha256(b"spiral-opt/turnback-v/center/v1\0"+raw)
    counts, records = [], bytearray()
    for slot in range(ledger.SLOTS):
        blob, totals, row, _ = case(raw,idx,slot)
        h.update(blob)
        counts.extend(totals)
        records.extend(row)
    return h.digest(), counts, records


def verify_groups(folder, params, panel, indices, workers):
    records = []
    with params.open("rb") as f, (folder/(panel+".groups")).open("rb") as stream, ProcessPoolExecutor(workers) as pool:
        for index in indices:
            start = index*design.GROUP
            f.seek(start*PARAM.size)
            jobs = [(start+i,f.read(PARAM.size)) for i in range(design.GROUP)]
            h = hashlib.sha256(b"spiral-opt/turnback-v/group/v1\0"+panel.encode()+b"\0"+struct.pack("<Q",start))
            totals = [0]*(ledger.SLOTS*ledger.METRICS)
            rows = bytearray()
            for digest, counts, details in pool.map(center_record,jobs,chunksize=4):
                h.update(digest)
                totals = [a+b for a,b in zip(totals,counts,strict=True)]
                rows.extend(details)
            stream.seek(index*ledger.GROUP.size)
            expected = stream.read(ledger.GROUP.size)
            assert ledger.GROUP.pack(h.digest(),*totals) == expected, (panel,index,h.hexdigest(),expected[:32].hex())
            actual = b"".join(DETAIL.pack(*r) for r in DETAIL.iter_unpack((folder/(panel+".rows")).read_bytes())
                              if start <= r[0] < start+design.GROUP)
            assert actual == rows
            records.append(dict(group=index,sha256=h.hexdigest(),actions=len(rows)//DETAIL.size))
    cases = len(indices)*design.GROUP*ledger.SLOTS
    return dict(groups=records,cases=cases,public_runs=4*cases,callback_calls=4*256*cases)


def one(job):
    raw, center, slot, row = job
    trace, _, actual, example = case(raw,center,slot,True)
    assert row == actual and example is not None, (center,slot)
    return hashlib.sha256(trace).digest(), example


def changes(folder, params, panel, workers):
    jobs = []
    with params.open("rb") as fp:
        for row in DETAIL.iter_unpack((folder/(panel+".rows")).read_bytes()):
            i, s, _, _, _, response, *_ = row
            if -1./6. <= response <= -1./6.+14./8192.:
                fp.seek(i*PARAM.size)
                jobs.append((fp.read(PARAM.size),i,s,DETAIL.pack(*row)))
    h = hashlib.sha256()
    changed, examples = 0, {}
    with ProcessPoolExecutor(workers) as pool:
        for digest, ex in pool.map(one,jobs,chunksize=4):
            h.update(digest)
            changed += ex["changed"]
            if ex["parent_gap"] > .001 >= ex["vertex_gap"]:
                key = "primary" if ex["slot"] in design.PRIMARY else "other"
                examples.setdefault(key+"_gain" if ex["changed"] else key+"_foregone",ex)
            for name, tol in (("coarse",.01),("strict",.001),("ultra",1e-8)):
                if ex["parent_gap"] <= tol < ex["vertex_gap"]:
                    examples.setdefault(name+("_lost" if ex["changed"] else "_protected"),ex)
    n = len(jobs)
    return dict(cases=n,selected_changes=changed,public_runs=5*n,callback_calls=5*256*n,
                ordered_sha256=h.hexdigest(),examples=examples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("params",type=Path)
    p.add_argument("panel",choices=tuple(design.PANELS))
    p.add_argument("out",type=Path)
    p.add_argument("--groups",nargs="+",type=int)
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    result = (verify_groups(a.folder,a.params,a.panel,a.groups,a.workers) if a.groups else
              changes(a.folder,a.params,a.panel,a.workers))
    write_json(a.out,result)
    print(a.panel,result["cases"],result["callback_calls"],flush=True)
