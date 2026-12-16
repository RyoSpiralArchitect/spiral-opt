"""Rank the registered sweep using only development rows and historical depth targets."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import numpy as np

from experiments.affine_finish.common import sha, write_json
from experiments.offset_v import RESULTS, data, design, layout, ledger

SLOTS = (*layout.DEPTH,*layout.INDEPENDENT)
COLUMNS = ("changed","coarse_lost","strict_lost","ultra_lost","linear_strict_gained",
           "depth_a","depth_b","independent_a","independent_b","historical_a","historical_b")


def sweep(cols, mask):
    """Cumulative 2D and 3D counts in the order of design.RULES."""
    index = (cols["improved"][mask].astype("i4")*8+cols["distance"][mask])*9+cols["error"][mask]
    arrays = [np.zeros(1,dtype="i8")]
    for kind in design.KINDS:
        if kind=="none":
            pos,n = index,1
        else:
            if kind in ("both","either"):
                merge = np.maximum if kind=="both" else np.minimum
                slope = merge(cols["raw"][mask],cols["scaled"][mask])
            else:
                slope = cols[kind][mask]
            pos,n = index+144*slope.astype("i4"),9
        counts = np.bincount(pos,minlength=n*144).reshape(n,2,8,9)
        prefix = counts.cumsum(0)[:8].cumsum(2).cumsum(3)
        arrays.append(np.stack((prefix.sum(1),prefix[:,1],prefix[:,0]),axis=1).ravel())
    out = np.concatenate(arrays)
    assert len(out)==len(design.RULES) and out[design.ALL]==mask.sum()
    return out


def tabulate(folder,panel):
    base = folder/panel
    receipt = json.loads((RESULTS/("dev-"+panel+"-packing.json")).read_text())
    for k in ("groups","bins"):
        assert sha(base.with_suffix("."+k))==receipt["streams"][k]
    groups = data.blocks(base.with_suffix(".groups"),54)
    assert len(groups)*256==layout.DEV
    cols = data.decode(groups,base.with_suffix(".bins"))
    s,p,v = (cols[k] for k in ("slot","parent","vertex"))
    linear = np.isin(s,design.populations()["linear"])
    strict = (p<2)&(v>=2)
    masks = [np.ones(len(s),dtype=bool),*((v<t)&(p>=t) for _,t in ledger.LEVELS),linear&strict,
             *(strict&(s==i) for i in SLOTS)]
    goal = json.loads((RESULTS/(panel+"-targets.json")).read_text())
    assert sha(base.with_suffix(".targets"))==goal["rows_sha256"]
    targets = np.fromfile(base.with_suffix(".targets"),dtype=ledger.dtype())
    assert len(targets)==goal["eligible"] and ((targets["parent"]<2)&(targets["vertex"]>=2)).all()
    history = data.bins(targets,data.load_modes())
    prior = [history["slot"]==i for i in layout.DEPTH]
    overlap = (history["center"]<layout.DEV)
    keep = strict&np.isin(s,layout.DEPTH)
    for k in data.FIELDS:
        assert np.array_equal(cols[k][keep],history[k][overlap]), k
    totals = [int(groups["counts"][:,i,4].sum()) for i in SLOTS]+goal["by_width"]
    values = np.column_stack([*(sweep(cols,m) for m in masks),*(sweep(history,m) for m in prior)])
    assert all(totals) and (values[:,5:]<=totals).all()
    return totals,values,[(cols,masks),(history,prior)]


def choose(tables):
    combined = sum(v for t,v in tables)
    totals = [n for t,v in tables for n in t]
    recovered = np.hstack([v[:,5:] for t,v in tables])
    cover = (10*recovered>=9*np.array(totals)).all(1)
    losses = combined[:,1]+combined[:,2]
    ok = (losses==0)&cover
    minimum = [min(Fraction(int(x),y) for x,y in zip(row,totals)) for row in recovered]

    def rank(i):
        return (-minimum[i],-combined[i,4],combined[i,0],i)

    def best(kinds):
        pool = [i for i,r in enumerate(design.RULES) if i and r.kind in kinds]
        eligible = [i for i in pool if ok[i]]
        qualified = [i for i in pool if cover[i]]
        top = min(eligible,key=rank) if eligible else min(qualified or pool,key=lambda i:(losses[i],*rank(i)))
        return dict(rule=top,eligible=len(eligible),coverage=len(qualified),tested=len(pool))

    all_rules = best(design.KINDS)
    diagnostic = all_rules["rule"]
    candidate = diagnostic if all_rules["eligible"] else 0
    families = {k:best((k,)) for k in design.KINDS}
    uncalibrated = best(("none","local"))
    controls = dict(parent=0,diagnostic=diagnostic,open=design.ALL,
                    uncalibrated=uncalibrated["rule"],scaled=families["scaled"]["rule"],
                    improved=design.matched(diagnostic,split="improved"),
                    unimproved=design.matched(diagnostic,split="unimproved"),
                    no_slope=design.matched(diagnostic,kind="none",tolerance=0),
                    no_limits=design.matched(diagnostic,distance=7,error=8))
    def info(i):
        rule = design.RULES[i]
        return dict(policy=vars(rule) if rule else None,qualified=bool(ok[i]),minimum=str(minimum[i]),
                    changed=int(combined[i,0]),losses=combined[i,1:4].tolist(),
                    linear_strict_gained=int(combined[i,4]),recovered=recovered[i].tolist())
    details = {str(i):info(i) for i in sorted(set(controls.values())|{r["rule"] for r in families.values()})}
    return dict(candidate=candidate,diagnostic=diagnostic,sweep=all_rules,uncalibrated=uncalibrated,
                families=families,controls=controls,denominators=totals,details=details)


def run(folder,out):
    inputs = [tabulate(folder,p) for p in layout.PANELS]
    selection = choose([(t,v) for t,v,_ in inputs])
    table = out/"development.json"
    with table.open("w") as stream:
        stream.write('{"columns":'+json.dumps(COLUMNS)+', "panels":{\n')
        for j,(panel,(t,v,checks)) in enumerate(zip(layout.PANELS,inputs)):
            for rule in sorted(set(selection["controls"].values())|{1,215,216,217,8856}):
                direct = []
                for cols,masks in checks:
                    use = data.use(cols,rule)
                    direct.extend(int((use&m).sum()) for m in masks)
                assert direct==v[rule].tolist(), (rule,direct,v[rule])
            if j:
                stream.write(',\n')
            stream.write(json.dumps(panel)+':{"denominators":'+json.dumps(t)+',"by_id":[\n')
            stream.write(',\n'.join(json.dumps(row,separators=(',',':')) for row in v.tolist()))
            stream.write(']}')
        stream.write('}}\n')
    selection.update(development_sha256=sha(table),calibration_sha256=sha(RESULTS/"calibration.json"),
                     protocol_sha256=sha(RESULTS.parent/"PROTOCOL.md"))
    write_json(out/"selection.json",selection)
    print(selection["sweep"],selection["controls"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    run(a.folder,a.out)
