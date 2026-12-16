"""Evaluate the addendum without changing any main-study decision."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.offset_v import RESULTS, data, design, ledger, score, transfer


def evaluate(folder,panel,*,save=False):
    base = folder/panel
    n = transfer.CENTERS
    groups = data.blocks(base.with_suffix(".groups"),18)
    counts = groups["counts"]
    assert len(groups)*256==n and (counts[:,:,:4].sum(2)==256).all()
    assert (counts[:,:,4]<=counts[:,:,:2].sum(2)).all()
    assert (counts[:,:,5]+counts[:,:,7]<=counts[:,:,6]).all() and (counts[:,:,6]<=256).all()
    rows = np.fromfile(base.with_suffix(".rows"),dtype=ledger.dtype())
    assert len(rows)==int(counts[:,:,5].sum())
    pos = rows["center"]*18+rows["slot"]
    assert (pos[1:]>pos[:-1]).all() and (rows["center"]<n).all()
    assert np.array_equal(np.bincount((rows["center"]//256)*18+rows["slot"],minlength=len(groups)*18),
                          counts[:,:,5].ravel())
    # Check the full-precision values against both grade columns.
    data.encode(rows,18,transfer.modes("frozen"))
    totals = counts.sum(0,dtype="i8")
    populations = design.populations(True)
    reports = {}
    masks = {}
    for key in transfer.POLICIES:
        control = key in ("parent","open")
        modes = transfer.modes("frozen" if control else key)
        cols = data.bins(rows,modes)
        mask = data.use(cols,(design.ALL if key=="open" else 0) if control else 2007)
        masks[key] = mask
        changed = {k:cols[k][mask] for k in data.FIELDS[:4]}
        reports[key] = {k:score.summarize(changed,s,totals,n) for k,s in populations.items()}
        if key=="union":
            per_slot = [score.summarize(changed,(j,),totals,n) for j in range(18)]
            location = {k:score.location(cols,populations[k],mask) for k in ("linear","depth","independent")}
            selected = rows[mask]
            if save:
                selected.tofile(base.with_suffix(".picked"))
            diff = selected["parent_gap"]-selected["vertex_gap"]
            comparisons = dict(better=int((diff>0).sum()),equal=int((diff==0).sum()),worse=int((diff<0).sum()))
    assert np.array_equal(masks["union"],masks["frozen"]|masks["additional"])
    main = reports["union"]
    checks = score.checks(main["all"],main,per_slot,True)
    for name in ("depth","independent"):
        checks[name+"_positive"] = main[name]["strict"]["ci99"][0]>0
        for s in populations[name]:
            cell = per_slot[s]
            checks["recover_"+str(s)] = cell["targets"]>0 and 10*cell["strict"]["gained"]>=9*cell["targets"]
    return dict(panel=panel,centers=n,offset=transfer.START,slots=18,cases=18*n,extra_calls=int(totals[:,6].sum()),
                shared_evaluations=n*18*256+int(totals[:,6].sum()),selection_sha256=sha(RESULTS/"selection.json"),
                recalibration_sha256=sha(RESULTS/"recalibration.json"),
                ordered_groups_sha256=sha256(groups["digest"].tobytes()).hexdigest(),
                streams=dict(groups=sha(base.with_suffix(".groups")),rows=sha(base.with_suffix(".rows")),
                             picked=sha256(selected.tobytes()).hexdigest()),
                checks=checks,final_gap=comparisons,location=location,by_rule=reports,by_slot=per_slot)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("panel",choices=transfer.PANELS)
    p.add_argument("out",type=Path)
    p.add_argument("--save",action="store_true",help="also derive the selected binary rows for callback replay")
    a = p.parse_args()
    result = evaluate(a.folder,a.panel,save=a.save)
    write_json(a.out/(a.panel+".json"),result)
    print(a.panel,result["checks"],result["final_gap"],flush=True)
