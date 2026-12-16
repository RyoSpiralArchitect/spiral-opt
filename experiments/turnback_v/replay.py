"""Pay both old endpoints on every historical row capable of changing a tracked grade."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from experiments import flank_reopen
from experiments.affine_finish.common import sha, write_json
from experiments.affine_finish.solver import PAIR
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.measured_v import HERE as PREVIOUS
from experiments.three_valleys.prepare import PARAM
from experiments.turnback_v import design, evidence, ledger


def one(job):
    key, raw = job
    center, slot, pc, vc, pad = ledger.QUERY.unpack(key)
    assert not pad and pc != vc
    params = PARAM.unpack(raw)
    tick, family, width, regime = design.CELLS[slot]
    f = design.objective(params, family, width, regime)
    old, trace = measured(flank_reopen.run, 119, f, tick/8)
    d = old["decision"]
    paid = old["observations"]
    assert d["offer"]["curvature"] and not d["use_v"]
    v = d["offer"]["vertex"]
    assert v != paid[-1][0]
    extra = f(v)
    depth = shape(params[0], regime)[1]
    pgap = old["fun"] + depth
    vgap = min(min(y for _,y in paid[:255]), extra) + depth
    assert (ledger.grade(pgap),ledger.grade(vgap)) == (pc,vc)
    g = evidence(paid[:255], (-16.,16.), d, paid[-1][0])
    row = ledger.record(center,slot,pc,vc,g,pgap,vgap) if g else b""
    h = hashlib.sha256(key + raw + trace + PAIR.pack(v,extra) + row)
    return h.digest(), row


def replay(old, out, panel, workers):
    params = old/(panel+".params")
    summary = json.loads((old/(panel+"-history.json")).read_text())
    source = json.loads((PREVIOUS/"results/parameters.json").read_text())
    assert sha(params) == source["panels"][panel]["sha256"]
    path = old/(panel+".queries")
    assert sha(path) == summary["query_sha256"]
    queries = path.read_bytes()
    jobs = []
    with params.open("rb") as fp:
        for i in range(0,len(queries),ledger.QUERY.size):
            key = queries[i:i+ledger.QUERY.size]
            fp.seek(ledger.QUERY.unpack(key)[0]*PARAM.size)
            jobs.append((key,fp.read(PARAM.size)))
    assert len(jobs) == summary["queries"]
    h = hashlib.sha256(b"spiral-opt/turnback-v/development/v1\0" + panel.encode() + b"\0")
    rows = out/(panel+".rows")
    with ProcessPoolExecutor(workers) as pool, rows.open("wb") as target:
        for digest,row in pool.map(one,jobs,chunksize=32):
            h.update(digest)
            target.write(row)
    summary.update(ordered_replays_sha256=h.hexdigest(), rows_sha256=sha(rows),
                   comparison_calls=len(jobs)*257, replayed=len(jobs),
                   actionable_grade_changes=rows.stat().st_size//ledger.ROW.size)
    write_json(out/(panel+"-development.json"),summary)
    print(panel,len(jobs),summary["actionable_grade_changes"],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("panel",choices=tuple(design.PANELS))
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    replay(a.old,a.out,a.panel,a.workers)
