"""Cross-runtime checks for all remaining opportunities and the first full group."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import struct
from experiments.affine_finish.common import sha, write_json
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.three_valleys.prepare import PARAM
from experiments.outer_v import design, layout, ledger, run

# Labels refer to the Linux masks. The first group is a separate sample and may overlap.
KEY = struct.Struct("<BIB104s")
ENTRY = struct.Struct("<IB32s32s32sBBBB")
LABELS = ("first_group","changed","other_opportunities")
FIELDS = ("coordinates","values","decision","eligible","changed","flat","grade")


def sample(panel,params,folder,output):
    with params.open("rb") as fp,output.open("wb") as target:
        for i in range(256):
            raw = fp.read(PARAM.size)
            for s in range(len(layout.cells(panel))):
                target.write(KEY.pack(0,i,s,raw))
        for row in ledger.ROW.iter_unpack((folder/(panel+".obs")).read_bytes()):
            i,s = row[:2]
            label = 1 if row[-3]<=2.**-46 else 2
            fp.seek(i*PARAM.size)
            target.write(KEY.pack(label,i,s,fp.read(PARAM.size)))


def callback(job):
    panel,(_,i,s,raw) = job
    p = PARAM.unpack(raw)
    t,f,w,r = layout.cells(panel)[s]
    result,trace = measured(run,2,layout.objective(p,f,w,r),t/8)
    xs = b"".join(trace[j:j+8] for j in range(0,len(trace),16))
    ys = b"".join(trace[j+8:j+16] for j in range(0,len(trace),16))
    d = result["decision"]
    grade = ledger.grade(result["fun"]+shape(p[0],r)[1])
    return ENTRY.pack(i,s,sha256(xs).digest(),sha256(ys).digest(),bytes.fromhex(result["decision_sha256"]),
                      d["features"] is not None,d["changed"],design.accept(8821,d["features"]),grade)


def scan(panel,path,out,workers):
    jobs = ((panel,k) for k in KEY.iter_unpack(path.read_bytes()))
    with out.open("wb") as target,ProcessPoolExecutor(workers) as pool:
        for record in pool.map(callback,jobs,chunksize=48):
            target.write(record)


def compare(panel,inputs,linux,macos,folder):
    stats = {k:dict(cases=0,differences=dict.fromkeys(FIELDS,0),first_difference={}) for k in LABELS}
    a = ENTRY.iter_unpack(linux.read_bytes())
    b = ENTRY.iter_unpack(macos.read_bytes())
    obs = ledger.ROW.iter_unpack((folder/(panel+".obs")).read_bytes())
    for (label,i,s,_),left,right in zip(KEY.iter_unpack(inputs.read_bytes()),a,b,strict=True):
        assert (i,s)==left[:2]==right[:2]
        if label:
            row = next(obs)
            assert row[:2]==(i,s) and left[5]==1 and left[6]==(label==1)
            assert left[7]==(row[11]==0) and left[8]==row[3 if left[6] else 2]
        record = stats[LABELS[label]]
        record["cases"] += 1
        for j,k in enumerate(FIELDS,2):
            if left[j]!=right[j]:
                record["differences"][k] += 1
                record["first_difference"].setdefault(k,[i,s])
    assert next(obs,None) is None
    return dict(panel=panel,inputs_sha256=sha(inputs),linux_sha256=sha(linux),macos_sha256=sha(macos),
                callback_calls_per_runtime=sum(x["cases"] for x in stats.values())*256,**stats)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",choices=layout.FRESH)
    p.add_argument("keys",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=2)
    sub = p.add_mutually_exclusive_group()
    sub.add_argument("--sample",nargs=2,type=Path,metavar=("PARAMS","FOLDER"))
    sub.add_argument("--compare",nargs=3,type=Path,metavar=("LINUX","MACOS","FOLDER"))
    a = p.parse_args()
    if a.compare:
        write_json(a.out,compare(a.panel,a.keys,*a.compare))
    else:
        if a.sample:
            sample(a.panel,*a.sample,a.keys)
        scan(a.panel,a.keys,a.out,a.workers)
