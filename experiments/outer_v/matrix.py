"""Validate opportunity rows and count the full design by exact integer bit sets."""
from hashlib import sha256
import json
import numpy as np
from experiments.offset_v import RESULTS as PREVIOUS
from experiments.affine_finish.common import sha
from experiments.outer_v import FEATURES, design, layout, ledger

COLUMNS = ("changed","coarse_lost","strict_lost","ultra_lost","linear_gained",
           "coarse_gained","strict_gained","ultra_gained")


def load(folder,panel,receipts,history):
    prefix = ("dev-" if history else "")+panel
    report = json.loads((receipts/(prefix+"-pool.json")).read_text())
    replay = json.loads((receipts/(prefix+"-replay.json")).read_text())
    file = folder/(panel+".obs")
    assert report["panel"]==replay["panel"]==panel and report["history"]==history
    assert replay["features_sha256"]==sha(file)
    assert file.stat().st_size==report["opportunities"]*ledger.ROW.size
    rows = np.fromfile(file,dtype=ledger.dtype())
    assert len(rows)==replay["opportunities"]
    n,m = layout.size(panel,history),len(layout.cells(panel))
    assert n==report["centers"]==replay["centers"] and report["slots"]==m
    keys = np.empty(len(rows),dtype="<u4,u1,u1,u1")
    for k,name in zip(keys.dtype.names,("center","slot","parent","vertex"),strict=True):
        keys[k] = rows[name]
    assert sha256(keys.tobytes()).hexdigest()==replay["keys_sha256"]==report["keys_sha256"]
    assert (rows["center"]<n).all() and (rows["slot"]<m).all()
    ids = rows["center"]*m+rows["slot"]
    assert (ids[1:]>ids[:-1]).all() and (rows["turn"]<=2).all()
    assert np.array_equal(np.bincount(rows["slot"],minlength=m),np.array(report["counts"])[:,5])
    for key in ("parent","vertex"):
        gap = rows[key+"_gap"]
        assert np.isfinite(gap).all() and np.array_equal(rows[key],(gap[:,None]<=[.01,.001,1e-8]).sum(axis=1))
    assert all(np.isfinite(rows[k]).all() for k in FEATURES)
    assert all((rows[k]>=0).all() for k in ("cap","cross","asymmetry","raw","scaled"))
    if history:
        previous = json.loads((PREVIOUS/(panel+".json")).read_text())
        old = previous["by_rule"]["2007"]
        assert report["incumbent_changes"]==old["all"]["changed"]
        for i,counts in enumerate(report["counts"]):
            for name,k in ledger.LEVELS:
                assert sum(counts[k:4])==previous["by_slot"][i][name]["hits"]
        if not panel.startswith("stress"):
            source = json.loads((PREVIOUS/"residual.json").read_text())["panels"][panel]
            p,v = rows["parent"],rows["vertex"]
            assert len(rows)==source["additional"]["all"]["additional_switches"]
            for name,k in ledger.LEVELS:
                grade = source["additional"]["all"][name]
                assert int(((p>=k)&(v<k)).sum())==grade["lost"]
                assert int(((v>=k)&(p<k)).sum())==grade["gained"]
            assert int(((p<2)&(v>=2)&(rows["slot"]%6<2)).sum())==source["location"]["linear"]["near"]
    return rows,report


def bits(mask):
    return int.from_bytes(np.packbits(mask,bitorder="little"),"little")


def table(rows):
    full = (1<<len(rows))-1
    turn = {"any":full,"flip":bits(rows["turn"]==1),"same":bits(rows["turn"]==2)}
    cap = {c:full if c is None else bits(rows["cap"]<=c) for c in design.CAPS}
    bend = {d:full if d is None else bits(rows["bend"]>=d) for d in design.BENDS}
    cross = {g:full if g is None else bits(rows["cross"]<=g) for g in design.CROSS}
    asym = {a:bits(rows["asymmetry"]>=a) for a in design.ASYMMETRY}
    prior = {(k,t):full if k=="none" else bits(rows[k]<=t) for k,t in design.PRIORS}
    p,v = rows["parent"],rows["vertex"]
    masks = [bits((p>=k)&(v<k)) for k in range(1,4)]
    masks += [bits((p<2)&(v>=2)&(rows["slot"]%6<2))]
    masks += [bits((p<k)&(v>=k)) for k in range(1,4)]
    out = np.zeros((len(design.RULES),len(COLUMNS)),dtype="i8")
    for i,r in enumerate(design.RULES[1:],1):
        chosen = turn[r.turn]&cap[r.cap]&bend[r.bend]&cross[r.cross]&asym[r.asymmetry]&prior[r.prior]
        out[i] = [chosen.bit_count(),*((chosen&b).bit_count() for b in masks)]
    return out


def use(rows,i):
    if i==0:
        return np.zeros(len(rows),dtype=bool)
    rule = design.RULES[i]
    keep = rows["asymmetry"]>=rule.asymmetry
    if rule.turn!="any":
        keep &= rows["turn"]==ledger.TURNS.index(rule.turn)
    if rule.cap is not None:
        keep &= rows["cap"]<=rule.cap
    if rule.bend is not None:
        keep &= rows["bend"]>=rule.bend
    if rule.cross is not None:
        keep &= rows["cross"]<=rule.cross
    key,tol = rule.prior
    if key!="none":
        keep &= rows[key]<=tol
    return keep
