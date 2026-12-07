"""Little-endian records for matched terminal choices."""
from pathlib import Path
import numpy as np

from experiments.background_crossing import design, guards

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
    return summarize(rows,*choose(rows,rule),primary)


def summarize(rows,cats,use,primary):
    pc=rows["parent"]
    witness=primary & (pc<2) & (rows["vertex"]>=2)
    return dict(witness=int(witness.sum()),recovered=int((witness&(cats>=2)).sum()),
                witness_ultra=int((witness&(cats>=3)).sum()),primary_strict=int((primary&(pc<2)&(cats>=2)).sum()),
                all_coarse=int(((pc<1)&(cats>=1)).sum()),switches=int(use.sum()),
                strict_lost=int(((pc>=2)&(cats<2)).sum()),coarse_lost=int(((pc>=1)&(cats<1)).sum()))

def guard_values(path,rows):
    feature=np.fromfile(path,dtype="<f8").reshape(-1,4)
    assert len(feature)==len(rows) and np.isfinite(feature).all()
    return feature


def choose_id(rows,feature,idx):
    if idx<len(design.RULES):
        return choose(rows,design.RULES[idx])
    g=guards.RULES[idx-(len(design.RULES)-1)]
    linear,quad,smooth,span=feature.T
    ok=(linear>=0)&(linear<=guards.TOLERANCES[g.tolerance])
    if g.veto: ok &= (quad if g.veto==1 else smooth)>2.**-12
    if g.span: ok &= span>=0 if g.span==1 else (span>=8)&(span<(9. if g.span==2 else 8.5))
    cat,use=choose(rows,design.Rule(0,0,g.window,g.point))
    return np.where(ok,cat,rows["parent"]),ok&use
