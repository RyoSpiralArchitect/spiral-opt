"""Descriptive nested slope tests with the original split and position/error limits."""
import argparse
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.offset_v import HERE, data, design, ledger, score, transfer


def describe(raw,panel):
    extended = panel in transfer.PANELS
    if extended:
        path = raw/"transfer/first"/(panel+".rows")
        cols = data.bins(np.fromfile(path,dtype=ledger.dtype()),transfer.modes("union"))
    else:
        folder = raw/"first"
        groups = data.blocks(folder/(panel+".groups"),18 if panel.startswith("stress") else 54)
        cols = data.decode(groups,folder/(panel+".bins"))
    out = []
    for t,tol in enumerate(design.TOLERANCE):
        rule = design.matched(2007,tolerance=t)
        mask = data.use(cols,rule)
        p,v = cols["parent"][mask],cols["vertex"][mask]
        row = dict(base_rule=rule,relative_tolerance=tol,changed=len(p),
                   additional_changes=len(p)-out[0]["changed"] if t else 0)
        for k,level in ledger.LEVELS:
            row[k] = dict(gained=int(((p<level)&(v>=level)).sum()),lost=int(((p>=level)&(v<level)).sum()))
        out.append(row)
    return out


def study(raw):
    return dict(plan_sha256=sha(HERE/"SENSITIVITY.md"),
                panels={p:describe(raw,p) for p in (*score.PANELS,*transfer.PANELS)})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    write_json(a.out,study(a.raw))
