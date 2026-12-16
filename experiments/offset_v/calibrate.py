"""Identify recurring slope levels on the old unlabeled A prefix."""
import argparse
from collections import defaultdict
from hashlib import sha256
import math
from pathlib import Path
from statistics import median
import struct

from experiments.affine_finish.common import write_json
from experiments.offset_v import design, ledger


def fit(rows):
    groups = {key:defaultdict(list) for key in ("raw","scaled")}
    index = {key:defaultdict(set) for key in groups}
    h = sha256()
    n = 0
    for i,raw,scaled in rows:
        n += 1
        h.update(struct.pack("<Idd",i,raw,scaled))
        for key,value in (("raw",raw),("scaled",scaled)):
            if not (value>0 and math.isfinite(value)):
                continue
            mantissa,exponent = math.frexp(value)
            bucket = math.ldexp(round(mantissa*2**24),exponent-24)
            groups[key][bucket].append(value)
            index[key][bucket].add(i)
    modes, chosen = {},{}
    for key in groups:
        bins = [b for b,c in index[key].items() if len(c)>=16]
        top = sorted(bins,key=lambda b:(-len(index[key][b]),b))[:2]
        modes[key] = [median(groups[key][b]) for b in top]
        chosen[key] = [dict(bin=b,centers=len(index[key][b]),samples=len(groups[key][b])) for b in top]
    return dict(centers=design.CALIBRATE,observations=n,inputs_sha256=h.hexdigest(),bins=chosen,modes=modes)


def stream(path):
    with path.open("rb") as fp:
        while buf:=fp.read(ledger.RAW.size):
            row = ledger.RAW.unpack(buf)
            if row[0]>=design.CALIBRATE:
                break
            yield row[0], row[8], row[9]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    result = fit(stream(a.rows))
    write_json(a.out,result)
    print(result)
