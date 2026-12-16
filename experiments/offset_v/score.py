"""Evaluate the frozen policies with gross losses and center-paired intervals."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from experiments.affine_finish.common import sha, write_json
from experiments.flank_gate.study import estimate
from experiments.offset_v import RESULTS, data, design, layout, ledger

PANELS = ("stress-a","stress-b",*layout.PANELS)


def hits(centers,parent,vertex,k,n,slots,base):
    gained = (parent<k)&(vertex>=k)
    lost = (vertex<k)&(parent>=k)
    differs = gained|lost
    ids = centers[differs]
    gains = int(gained.sum())
    losses = int(lost.sum())
    net = gains-losses
    sq = 0
    if len(ids):
        starts = np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]
        delta = np.where(gained[differs],1,-1)
        totals = np.add.reduceat(delta,starts)
        sq = int(totals@totals)
    return dict(parent=base,hits=base+net,gained=gains,lost=losses,net=net,
                squared_center_sum=sq,**estimate(net,sq,n,slots))


def summarize(cols,slots,counts,n):
    baseline = counts[list(slots)].sum(axis=0,dtype="i8")
    keep = np.isin(cols["slot"],slots)
    center,parent,vertex = (cols[k][keep] for k in ("center","parent","vertex"))
    out = dict(cases=n*len(slots),targets=int(baseline[4]),eligible=int(baseline[5]),
               changed=len(center),inherited=int(baseline[7]))
    for name,k in ledger.LEVELS:
        out[name] = hits(center,parent,vertex,k,n,len(slots),int(baseline[k:4].sum()))
    assert out["strict"]["gained"]<=out["targets"]
    return out


def checks(all_cases,by_name,per_slot,stress):
    tests = {key+"_preserved":all_cases[key]["lost"]==0 for key in ("coarse","strict")}
    if not stress:
        for i in (*layout.DEPTH,*layout.INDEPENDENT):
            slot = per_slot[i]
            tests["recover_"+str(i)] = slot["targets"]>0 and 10*slot["strict"]["gained"]>=9*slot["targets"]
        for name in ("depth","independent"):
            tests[name+"_positive"] = by_name[name]["strict"]["ci99"][0]>0
    return tests


def location(cols,slots,mask):
    """Where the selected gains lie in the two registered grids."""
    include = (cols["parent"]<2)&(cols["vertex"]>=2)&np.isin(cols["slot"],slots)
    def histogram(use):
        return {k:np.bincount(cols[k][use],minlength=n).tolist()
                for k,n in (("improved",2),("distance",8),("error",9),("local",9),("scaled",9))}
    return dict(switchable=histogram(include),recovered=histogram(include&mask))


def score(folder,panel):
    lock = RESULTS/"selection.json"
    frozen = json.loads(lock.read_text())
    assert frozen["calibration_sha256"]==sha(RESULTS/"calibration.json")
    stress = panel.startswith("stress")
    n = design.STRESS if stress else layout.PANELS[panel][0]
    slots = 18 if stress else 54
    base = folder/panel
    blocks = data.blocks(base.with_suffix(".groups"),slots)
    c = blocks["counts"]
    assert len(c)*layout.GROUP==n and (c[:,:,:4].sum(2)==layout.GROUP).all()
    assert (c[:,:,4]<=c[:,:,:2].sum(2)).all()
    assert (c[:,:,5]+c[:,:,7]<=c[:,:,6]).all() and (c[:,:,6]<=layout.GROUP).all()
    counts = c.sum(0,dtype="i8")
    cols = data.decode(blocks,base.with_suffix(".bins"))
    populations = design.populations(stress)
    controls = frozen["controls"]
    reports = {}
    for i in dict.fromkeys(controls.values()):
        mask = data.use(cols,i)
        subset = {k:cols[k][mask] for k in data.FIELDS[:4]}
        reports[str(i)] = {k:summarize(subset,s,counts,n) for k,s in populations.items()}
        if i==frozen["diagnostic"]:
            per_slot = [summarize(subset,(j,),counts,n) for j in range(slots)]
            hist = {k:location(cols,populations[k],mask) for k in ("linear","depth","independent")}
            picked = np.fromfile(base.with_suffix(".picked"),dtype=ledger.dtype())
            recovered = data.bins(picked,data.load_modes())
            assert all(np.array_equal(cols[k][mask],recovered[k]) for k in data.FIELDS)
            assert all((np.isfinite(picked[k])&(picked[k]>=0)).all() for k in ledger.NAMES)
            for k in ("parent","vertex"):
                gap = picked[k+"_gap"]
                assert np.isfinite(gap).all() and np.array_equal(picked[k],sum((gap<=q).astype("u1") for q in (.01,.001,1e-8)))
            delta = picked["parent_gap"]-picked["vertex_gap"]
            comparisons = dict(better=int((delta>0).sum()),equal=int((delta==0).sum()),worse=int((delta<0).sum()))
    diagnostic = reports[str(frozen["diagnostic"])]
    checks_passed = checks(diagnostic["all"],diagnostic,per_slot,stress)
    assert diagnostic["all"]["changed"]==sum(comparisons.values())
    assert diagnostic["all"]["changed"]==sum(reports[str(controls[k])]["all"]["changed"] for k in ("improved","unimproved"))
    return dict(panel=panel,centers=n,slots=slots,cases=slots*n,extra_calls=int(counts[:,6].sum()),
                shared_evaluations=n*slots*256+int(counts[:,6].sum()),
                ordered_groups_sha256=sha256(blocks["digest"].tobytes()).hexdigest(),
                streams={k:sha(base.with_suffix("."+k)) for k in ("groups","bins","picked")},
                selection_sha256=sha(lock),diagnostic=frozen["diagnostic"],controls=controls,
                checks=checks_passed,final_gap=comparisons,location=hist,by_rule=reports,by_slot=per_slot)


def adoption(out):
    selection = json.loads((RESULTS/"selection.json").read_text())
    candidate = selection["candidate"]
    diagnostic = selection["diagnostic"]
    checks = {"development":candidate==diagnostic and candidate>0 and selection["details"][str(candidate)]["qualified"]}
    failures = {}
    for panel in PANELS:
        report = json.loads((out/(panel+".json")).read_text())
        assert report["selection_sha256"]==sha(RESULTS/"selection.json") and report["diagnostic"]==diagnostic
        failed = [k for k,v in report["checks"].items() if not v]
        checks[panel] = not failed
        if failed:
            failures[panel] = failed
    return dict(parent_turnback=1478,candidate=candidate,rule=candidate if all(checks.values()) else 0,
                passed=checks,failures=failures,selection_sha256=sha(RESULTS/"selection.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("panel",choices=(*PANELS,"adoption"))
    p.add_argument("out",type=Path)
    a = p.parse_args()
    result = adoption(a.out) if a.panel=="adoption" else score(a.folder,a.panel)
    write_json(a.out/(a.panel+".json"),result)
    print(a.panel,result.get("checks",result.get("passed")),result.get("final_gap"),flush=True)
