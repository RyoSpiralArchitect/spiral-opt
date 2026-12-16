"""Reconstruct every opportunity with two real 256-call public solvers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from experiments.affine_finish.common import sha, write_json
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.three_valleys.prepare import PARAM
from experiments.outer_v import parent, layout, ledger, run


def replay(job):
    panel,key,raw,selected = job
    i,s,pc,vc = key
    p = PARAM.unpack(raw)
    t,f,w,r = layout.cells(panel)[s]
    fn = layout.objective(p,f,w,r)
    before,a = measured(parent.run,2007,fn,t/8)
    opened,b = measured(run,1,fn,t/8)
    old = before["decision"]
    d = opened["decision"]
    assert not old["changed"] and not old["inherited"] and d["changed"],(panel,key)
    assert a[:-16]==b[:-16] and a[-16:]!=b[-16:]
    assert old["evidence"]==d["offset"] and d["planned"]==before["observations"][-1][0]
    assert old["previous"]["offer"]["vertex"]==opened["observations"][-1][0]
    depth = shape(p[0],r)[1]
    pg,vg = before["fun"]+depth,opened["fun"]+depth
    assert (pc,vc)==(ledger.grade(pg),ledger.grade(vg)),(panel,key)
    row = ledger.encode(key,d["features"],pg,vg)
    digest = sha256(raw+row+bytes.fromhex(before["trace_sha256"])+bytes.fromhex(opened["trace_sha256"]))
    use = False
    if selected is not None:
        chosen,c = measured(run,selected,fn,t/8)
        use = chosen["decision"]["changed"]
        assert chosen["decision"]["features"]==d["features"]
        assert c==(b if use else a) and chosen["fun"]==(opened if use else before)["fun"]
        digest.update(bytes.fromhex(chosen["trace_sha256"]))
    return row,digest.digest(),use


def record(folder,params,panel,workers,selection=None):
    info = json.loads((folder/(panel+"-pool.json")).read_text())
    path = folder/(panel+".keys")
    assert sha(path)==info["keys_sha256"] and info["opportunities"]*ledger.KEY.size==path.stat().st_size
    keys = path.read_bytes()
    selected = json.loads(selection.read_text())["diagnostic"] if selection else None
    h = sha256(b"spiral-opt/outer-v/callbacks/v1\0"+panel.encode()+b"\0")
    output = folder/(panel+".obs")
    count = 0
    with params.open("rb") as fp,output.open("wb") as target,ProcessPoolExecutor(workers) as pool:
        def jobs():
            for key in ledger.KEY.iter_unpack(keys):
                fp.seek(key[0]*PARAM.size)
                yield panel,key,fp.read(PARAM.size),selected
        for row,digest,use in pool.map(replay,jobs(),chunksize=48):
            target.write(row)
            h.update(digest)
            count += use
    n = info["opportunities"]
    assert output.stat().st_size==ledger.ROW.size*n
    runs = n*(2 if selected is None else 3)
    return dict(panel=panel,centers=info["centers"],params_sha256=sha(params),keys_sha256=sha(path),
                features_sha256=sha(output),ordered_sha256=h.hexdigest(),opportunities=n,public_runs=runs,
                physical_calls=256*runs,diagnostic=selected,changes=count if selected is not None else None,
                selection_sha256=sha(selection) if selection else None)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("params",type=Path)
    p.add_argument("panel",choices=layout.FRESH)
    p.add_argument("--selection",type=Path)
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    result = record(a.folder,a.params,a.panel,a.workers,a.selection)
    write_json(a.folder/(a.panel+"-replay.json"),result)
    print(result,flush=True)
