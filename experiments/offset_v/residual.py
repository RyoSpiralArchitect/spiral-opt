"""An A-motivated location hypothesis. Recount its conditional coverage and full switching cost."""
import argparse
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.offset_v import HERE, data, design, layout, ledger, score


def check(folder,panel):
    n = layout.PANELS[panel][0]
    groups = data.blocks(folder/(panel+".groups"),54)
    cols = data.decode(groups,folder/(panel+".bins"))
    totals = groups["counts"].sum(0,dtype="i8")
    use = data.use(cols,2007)
    near = data.use(cols,84)
    assert design.RULES[84]==design.Rule("none",0,"improved",1,2)
    extra = near&~use
    good = (cols["parent"]<2)&(cols["vertex"]>=2)
    populations = design.populations()
    additional = {k:cols[k][extra] for k in data.FIELDS[:4]}
    # Rule 2007 stays intact, so only extra changes contribute new gains and losses.
    changes = {key:score.summarize(additional,s,totals,n) for key,s in populations.items()}
    for k,out in changes.items():
        changes[k] = dict(additional_switches=out["changed"],
                          **{j:{f:out[j][f] for f in ("gained","lost","net")} for j,_ in ledger.LEVELS})
    residuals = {}
    for key in ("linear","depth","independent","ratio_preserved"):
        slots = populations[key]
        targets = int(totals[list(slots),4].sum())
        eligible = good&np.isin(cols["slot"],slots)
        left = eligible&~use
        covered = int((left&near).sum())
        assert covered==changes[key]["strict"]["gained"]
        residuals[key] = dict(targets=targets,recovered=int((eligible&use).sum()),
                              ineligible=targets-int(eligible.sum()),eligible_residuals=int(left.sum()),
                              improved=int((left&(cols["improved"]==1)).sum()),near=covered)
    linear = residuals["linear"]
    return dict(panel=panel,role="hypothesis" if panel=="confirm-a" else "check",
                location=residuals,additional=changes,
                location_prediction=linear["eligible_residuals"]>0 and 10*linear["near"]>=9*linear["eligible_residuals"],
                losses_at_both=all(changes["all"][k]["lost"]>0 for k in ("coarse","strict")))


def study(folder):
    return dict(plan_sha256=sha(HERE/"RESIDUAL.md"),base=2007,added=84,
                panels={p:check(folder,p) for p in layout.PANELS})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    write_json(a.out,study(a.folder))
