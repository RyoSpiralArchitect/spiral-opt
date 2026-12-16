"""Cross-runtime check on the first group, all switches and nearby rejected slopes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import struct
from experiments.affine_finish.common import sha, write_json
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.three_valleys.prepare import PARAM
from experiments.turnback_v.portability import ENTRY
from experiments.offset_v import design, layout, ledger, run, transfer

# Label 0 is the first group. Labels 1 and 2 are the accepted and rejected near-mode sets.
KEY = struct.Struct("<BIB104s")
LABELS = ("first_group","changed","nearby_rejected")


def sample(panel,params,folder,output):
    import numpy as np
    extended = panel in transfer.PANELS
    slots = 18 if extended else 54
    modes = transfer.modes("union" if extended else "frozen")["scaled"]
    rows = np.memmap(folder/(panel+".rows"),dtype=ledger.dtype(),mode="r")
    picked = sha256()
    with params.open("rb") as fp,output.open("wb") as target:
        for i in range(256):
            raw = fp.read(PARAM.size)
            for s in range(slots):
                target.write(KEY.pack(0,i,s,raw))
        for start in range(0,len(rows),262144):
            batch = rows[start:start+262144]
            gap = np.minimum.reduce([abs(batch["scaled"]/level-1) for level in modes])
            for j in np.flatnonzero((gap<=2**-10)&(batch["distance"]<=.5)):
                row = batch[j]
                i,s = int(row["center"]),int(row["slot"])
                fp.seek(i*PARAM.size)
                accepted = gap[j]<=2**-46
                if accepted:
                    picked.update(row.tobytes())
                target.write(KEY.pack(1 if accepted else 2,i,s,fp.read(PARAM.size)))
    assert picked.hexdigest()==sha(folder/(panel+".picked"))


def callback(job):
    panel,(label,i,s,raw) = job
    extended = panel in transfer.PANELS
    p = PARAM.unpack(raw)
    t,f,w,r = (design.OFF_GRID if extended else layout.CELLS)[s]
    fn = layout.objective(p,f,w,r)
    solver,key = (transfer.run,"union") if extended else (run,2007)
    result,trace = measured(solver,key,fn,t/8)
    xs = b"".join(trace[j:j+8] for j in range(0,len(trace),16))
    ys = b"".join(trace[j+8:j+16] for j in range(0,len(trace),16))
    grade = ledger.grade(result["fun"]+shape(p[0],r)[1])
    return ENTRY.pack(i,s,sha256(xs).digest(),sha256(ys).digest(),bytes.fromhex(result["decision_sha256"]),
                      result["decision"]["changed"],grade)


def scan(panel,path,out,workers):
    jobs = ((panel,k) for k in KEY.iter_unpack(path.read_bytes()))
    with out.open("wb") as target,ProcessPoolExecutor(workers) as pool:
        for record in pool.map(callback,jobs,chunksize=32):
            target.write(record)


def compare(panel,inputs,linux,macos):
    fields = ("coordinates","values","decision","changed","grade")
    stats = {k:dict(cases=0,differences=dict.fromkeys(fields,0),first_difference={}) for k in LABELS}
    a = ENTRY.iter_unpack(linux.read_bytes())
    b = ENTRY.iter_unpack(macos.read_bytes())
    for (label,i,s,_),left,right in zip(KEY.iter_unpack(inputs.read_bytes()),a,b,strict=True):
        assert (i,s)==left[:2]==right[:2]
        if label:
            assert left[5]==(label==1)
        record = stats[LABELS[label]]
        record["cases"] += 1
        for j,k in enumerate(fields,2):
            if left[j]!=right[j]:
                record["differences"][k] += 1
                record["first_difference"].setdefault(k,[i,s])
    return dict(panel=panel,inputs_sha256=sha(inputs),linux_sha256=sha(linux),macos_sha256=sha(macos),
                callback_calls_per_runtime=sum(x["cases"] for x in stats.values())*256,**stats)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",choices=(*layout.PANELS,*transfer.PANELS))
    p.add_argument("keys",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--sample",nargs=2,type=Path,metavar=("PARAMS","FOLDER"))
    p.add_argument("--compare",nargs=2,type=Path,metavar=("LINUX","MACOS"))
    a = p.parse_args()
    if a.compare:
        write_json(a.out,compare(a.panel,a.keys,*a.compare))
    else:
        if a.sample:
            sample(a.panel,*a.sample,a.keys)
        scan(a.panel,a.keys,a.out,a.workers)
