"""Descriptive only. Keep the previously fixed selection and gates untouched."""
import argparse
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.outer_v import HERE, layout, ledger, matrix


def analyze(folder, panel, receipts, history):
    x, _ = matrix.load(folder, panel, receipts, history)
    linear = x["slot"]%6<2
    p,v = x["parent"],x["vertex"]
    target = (p<2)&(v>=2)&linear
    common = [s for s,(tick,f,_,r) in enumerate(layout.cells(panel)) if tick==1 and f==0 and r in (0,2,3)]
    def describe(mask):
        hist = np.bincount(x["turn"][mask],minlength=3)
        n = int(hist.sum())
        k = 2 if panel.startswith("stress") else 1
        return dict(total=n,centers=len(np.unique(x["center"][mask])),
                    **dict(zip(ledger.TURNS,hist.tolist())),above_90=bool(n and 10*hist[k]>9*n))
    both = (x["turn"]==2)&(x["outer_left"]<x["left"])&(x["outer_right"]<x["right"])
    losses = {name:int((both&(p>=k)&(v<k)).sum()) for name,k in ledger.LEVELS}
    hits = int((both&target).sum())
    # Post-hoc descriptions of the two populations. No new switching threshold.
    def profile(mask):
        used = x[mask & both]
        steep = np.maximum(used["left"],used["right"])
        return dict(cases=len(used),centers=len(np.unique(used["center"])),
                    families=np.bincount(used["slot"]%6//2,minlength=3).tolist(),
                    slope_range=[float(steep.min()),float(steep.max())] if len(used) else None)
    cap = x["cap"]
    missed = cap[target&(cap>0)]
    unsafe = cap[p>v]
    return dict(targets=describe(target), common=describe(target&np.isin(x["slot"],common)),
                same_and_shallower=dict(changed=int(both.sum()),linear_gained=hits,
                                        recovery_at_least_90=bool(target.any() and 10*hits>=9*target.sum()),
                                        lost=losses,post_hoc=dict(linear_gains=profile(target),
                                                                  strict_losses=profile((p>=2)&(v<2)))),
                flat_misses=len(missed),nonzero_range=[float(missed.min()),float(missed.max())] if len(missed) else None,
                first_unsafe=float(unsafe.min()) if len(unsafe) else None,
                full_safe_cut_exists=bool(not len(unsafe) or not target.any() or cap[target].max()<unsafe.min()))


def report(raw, receipts):
    def group(part, history):
        return {p:analyze(raw/part, p, receipts, history) for p in layout.FRESH}
    return dict(plan_sha256=sha(HERE/"DIRECTION.md"),development=group("dev",True),fresh=group("first",False))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw",type=Path)
    ap.add_argument("receipts",type=Path)
    args = ap.parse_args()
    write_json(args.receipts/"direction.json",report(args.raw,args.receipts))
