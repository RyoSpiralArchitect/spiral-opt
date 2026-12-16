"""Replay a fixed first group and all rule 30 changes on another runtime."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct

from experiments.affine_finish.common import sha, write_json
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.bilateral_finish.design import parameters
from experiments.three_valleys.prepare import PARAM
from experiments.turnback_v import HERE, design, ledger, run
from experiments.turnback_v.score import DETAIL

# Center index, slot, x and y hashes, decision hash, changed bit and grade.
ENTRY = struct.Struct("<IB32s32s32sBB")


def cases(folder, panel):
    path = folder/(panel+".rows")
    first = [(i,s) for i in range(256) for s in range(54)] if panel=="confirm-a" else []
    # Keep the samples separate even if an action happens to fall in the first group.
    window = [(row[0],row[1]) for row in DETAIL.iter_unpack(path.read_bytes()) if -1/6<=row[5]<=-1/6+14/8192]
    return first,window


def parameters_for(keys, panel, source):
    reg = json.loads((HERE/"results/parameters.json").read_text())["panels"][panel]
    take = {i for i,_ in keys}
    if source:
        assert sha(source) == reg["sha256"]
        result = {}
        with source.open("rb") as f:
            for i in sorted(take):
                f.seek(i*PARAM.size)
                result[i] = f.read(PARAM.size)
        return result
    # Reconstruct the entire byte stream without keeping all historical centers in RAM.
    skip = {item["draw"]:item["center_hex"] for item in reg["skipped_duplicates"]}
    h, result, count = sha256(),{},0
    for num,p in enumerate(parameters(reg["seed"])):
        if num in skip:
            assert p[0].hex() == skip[num]
            continue
        raw = PARAM.pack(*p)
        h.update(raw)
        if count in take:
            result[count] = raw
        count += 1
        if count == reg["centers"]:
            break
    assert h.hexdigest() == reg["sha256"]
    assert set(result) == take
    return result


def callback(job):
    i,s,raw = job
    p = PARAM.unpack(raw)
    tick,f,w,r = design.CELLS[s]
    actual, trace = measured(run,1478,design.objective(p,f,w,r),tick/8)
    xs = b"".join(trace[j:j+8] for j in range(0,len(trace),16))
    ys = b"".join(trace[j+8:j+16] for j in range(0,len(trace),16))
    grade = ledger.grade(actual["fun"]+shape(p[0],r)[1])
    return ENTRY.pack(i,s,sha256(xs).digest(),sha256(ys).digest(),bytes.fromhex(actual["decision_sha256"]),
                      actual["decision"]["changed"],grade)


def scan(folder, panel, out, source, workers):
    first, window = cases(folder,panel)
    keys = first+window
    data = parameters_for(keys,panel,source)
    with ProcessPoolExecutor(workers) as pool, out.open("wb") as target:
        for record in pool.map(callback,((i,s,data[i]) for i,s in keys),chunksize=16):
            target.write(record)


def compare(folder, panel, left, right):
    def describe(data, keys):
        fields = ("coordinates","values","decision","changed","grade")
        differences = dict.fromkeys(fields,0)
        examples = {}
        for (i,s),(a,b) in zip(keys,data,strict=True):
            assert a[:2] == b[:2] == (i,s)
            for k,name in enumerate(fields,2):
                if a[k]!=b[k]:
                    differences[name] += 1
                    examples.setdefault(name,[i,s])
        return dict(cases=len(keys),differences=differences,first_differences=examples)
    first, window = cases(folder,panel)
    pairs = list(zip(ENTRY.iter_unpack(left.read_bytes()),ENTRY.iter_unpack(right.read_bytes()),strict=True))
    return dict(panel=panel,linux_sha256=sha(left),macos_sha256=sha(right),
                callback_calls_per_runtime=len(pairs)*256,
                first_group=describe(pairs[:len(first)],first),response_changes=describe(pairs[len(first):],window))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("panel",choices=tuple(design.PANELS))
    p.add_argument("out",type=Path)
    p.add_argument("--params",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--compare",nargs=2,type=Path)
    a = p.parse_args()
    if a.compare:
        write_json(a.out,compare(a.folder,a.panel,*a.compare))
    else:
        scan(a.folder,a.panel,a.out,a.params,a.workers)
