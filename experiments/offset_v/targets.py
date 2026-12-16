"""Replay every historical depth-only target including cases excluded by the switch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from experiments.affine_finish.common import sha, write_json
from experiments.affine_finish.solver import PAIR
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.three_valleys.prepare import PARAM
from experiments.turnback_v.ledger import QUERY
from experiments.offset_v import incumbent, layout, ledger, observe


def replay(job):
    key, raw = job
    i,s,pc,vc,pad = QUERY.unpack(key)
    assert not pad and s in layout.DEPTH and pc<2<=vc
    p = PARAM.unpack(raw)
    t,f,w,r = layout.CELLS[s]
    fn = layout.objective(p,f,w,r)
    parent, trace = measured(incumbent.run,1478,fn,t/8)
    d = parent["decision"]
    points = parent["observations"]
    assert d["previous"]["offer"]["curvature"] and not d["changed"]
    v = d["previous"]["offer"]["vertex"]
    assert v != points[-1][0]
    value = fn(v)
    depth = shape(p[0],r)[1]
    pg = parent["fun"]+depth
    vg = min(value,min(y for _,y in points[:255]))+depth
    assert (pc,vc)==(ledger.grade(pg),ledger.grade(vg))
    obs = observe(points[:255],(-16.,16.))
    row = ledger.encode(i,s,pc,vc,obs,pg,vg) if obs else b""
    return sha256(key+raw+trace+PAIR.pack(v,value)+row).digest(),row


def run(previous, folder, panel, workers):
    params, path = previous/(panel+".params"), previous/"depth"/(panel+".queries")
    ref = incumbent.HERE/"results"
    summary = json.loads((ref/(panel+"-depth.json")).read_text())
    assert sha(params) == json.loads((ref/"parameters.json").read_text())["panels"][panel]["sha256"]
    assert sha(path) == summary["queries_sha256"]
    keys = path.read_bytes()
    jobs = []
    counts = [0,0]
    with params.open("rb") as fp:
        for i,s,*rest in QUERY.iter_unpack(keys):
            fp.seek(i*PARAM.size)
            jobs.append((QUERY.pack(i,s,*rest),fp.read(PARAM.size)))
            counts[s-30] += 1
    assert len(jobs)==summary["targets"]
    h = sha256(b"spiral-opt/offset-v/targets/v1\0"+panel.encode()+b"\0")
    dest = folder/(panel+".targets")
    with ProcessPoolExecutor(workers) as pool, dest.open("wb") as stream:
        for digest,row in pool.map(replay,jobs,chunksize=32):
            h.update(digest)
            stream.write(row)
    result = dict(panel=panel,queries_sha256=summary["queries_sha256"],targets=len(jobs),by_width=counts,
                  eligible=dest.stat().st_size//ledger.RAW.size,rows_sha256=sha(dest),ordered_sha256=h.hexdigest(),
                  comparison_calls=257*len(jobs))
    write_json(folder/(panel+"-targets.json"),result)
    print(result,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("panel",choices=tuple(layout.PANELS))
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    run(a.previous,a.folder,a.panel,a.workers)
