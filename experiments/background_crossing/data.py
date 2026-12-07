"""Little-endian records for matched terminal choices."""
from pathlib import Path
import numpy as np

from experiments.background_crossing import design

MODEL=np.dtype([("window","u1"),("actions","u1"),("cats","u1"),("pad","u1")])
ROW=np.dtype([("center","<u4"),("slot","u1"),("parent","u1"),("vertex","u1"),("pad","u1"),("models",MODEL,6)])
METRICS=("parent_strict","parent_coarse","parent_ultra","old_v_residual","eligible","distinct","extra")
GROUP=np.dtype([("hash","u1",32),("counts","<u2",(len(design.CELLS),len(METRICS)))])


def read(path,slots):
    assert Path(path).stat().st_size%ROW.itemsize==0
    r=np.fromfile(path,dtype=ROW)
    key=r["center"].astype("i8")*slots+r["slot"]
    assert (np.diff(key)>0).all() and (r["slot"]<slots).all()
    assert (r["pad"]==0).all() and (r["models"]["pad"]==0).all()
    assert (r["parent"]<=3).all() and (r["vertex"]<=3).all()
    assert (r["models"]["window"]<=5).all() and (r["models"]["actions"]<8).all() and (r["models"]["cats"]<64).all()
    return r


def choose(rows,rule):
    if rule is None:
        return rows["parent"],np.zeros(len(rows),dtype=bool)
    model=rows["models"][:,3*rule.side+rule.ladder]
    use=(model["window"]<=rule.window) & ((model["actions"]&(1<<rule.point))!=0)
    cat=(model["cats"]>>(2*rule.point))&3
    return np.where(use,cat,rows["parent"]),use


def observations(rows,rule,primary):
    cats,use=choose(rows,rule)
    pc=rows["parent"]
    witness=primary & (pc<2) & (rows["vertex"]>=2)
    return dict(witness=int(witness.sum()),recovered=int((witness&(cats>=2)).sum()),
                witness_ultra=int((witness&(cats>=3)).sum()),primary_strict=int((primary&(pc<2)&(cats>=2)).sum()),
                all_coarse=int(((pc<1)&(cats>=1)).sum()),switches=int(use.sum()),
                strict_lost=int(((pc>=2)&(cats<2)).sum()),coarse_lost=int(((pc>=1)&(cats<1)).sum()))
