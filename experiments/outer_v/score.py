"""Evaluate the locked switch and descriptive controls on the identical paid histories."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.offset_v.design import populations
from experiments.offset_v.score import hits
from experiments.outer_v import RESULTS, design, layout, ledger, matrix


def controls(selection):
    ids = dict(selection["controls"])
    ids.update(scaled_tight=2, raw_tight=3, scaled_loose=4, raw_loose=5)
    ids["scaled_flip"] = design.matched(2, turn="flip")
    flat = ids["geometry"]
    assert flat == design.matched(1, cap=0.)
    ids["flat_flip"] = design.matched(flat, turn="flip")
    ids["flat_cross"] = design.matched(flat, cross=1/32)
    ids["flat_flip_cross"] = design.matched(flat, turn="flip", cross=1/32)
    for k in (3, 5, 7, 9, 16):
        ids["cap_2^-"+str(k)] = design.matched(1, cap=2.**-k)
    return ids


def summary(chosen, slots, totals, opportunities, n):
    counts = totals[list(slots)].sum(0)
    part = chosen[np.isin(chosen["slot"], slots)]
    c, p, v = (part[key] for key in ("center", "parent", "vertex"))
    delta = part["vertex_gap"]-part["parent_gap"]
    out = dict(cases=n*len(slots), curvature_targets=int(counts[4]), eligible=int(counts[5]),
               targets=int(opportunities[list(slots)].sum()), changed=len(c),
               better=int((delta<0).sum()), equal=int((delta==0).sum()), worse=int((delta>0).sum()))
    assert out["targets"] <= out["curvature_targets"]
    for name,k in ledger.LEVELS:
        out[name] = hits(c, p, v, k, n, len(slots), int(counts[k:4].sum()))
    assert out["strict"]["gained"] <= out["targets"]
    return out


def checks(all_cases, linear, stress):
    gates = {key+"_preserved": all_cases[key]["lost"] == 0 for key,_ in ledger.LEVELS}
    if not stress:
        gates.update(nonempty=linear["targets"] > 0,
                     recovery=10*linear["strict"]["gained"] >= 9*linear["targets"],
                     positive=linear["strict"]["ci99"][0] > 0)
    return gates


def score(folder, panel, receipts=RESULTS, history=False):
    lock = receipts/"selection.json"
    frozen = json.loads(lock.read_text())
    ids = controls(frozen)
    rows, pool = matrix.load(folder, panel, receipts, history)
    n,m = pool["centers"],pool["slots"]
    counts = np.asarray(pool["counts"], dtype="i8")
    stress = panel.startswith("stress")
    pop = populations(stress)
    targets = (rows["parent"]<2)&(rows["vertex"]>=2)
    per_slot = np.bincount(rows["slot"][targets], minlength=m)
    linear = targets & np.isin(rows["slot"], pop["linear"])
    masks = {str(i):matrix.use(rows, i) for i in sorted(set(ids.values()))}
    reports, hashes = {}, {}
    for key, use in masks.items():
        subset = rows[use]
        hashes[key] = sha256(use.tobytes()).hexdigest()
        reports[key] = {name:summary(subset,s,counts,per_slot,n) for name,s in pop.items()}
    chosen = str(ids["diagnostic"])
    selected = rows[masks[chosen]]
    slots = [summary(selected,(i,),counts,per_slot,n) for i in range(m)]
    if not history:
        replay = json.loads((receipts/(panel+"-replay.json")).read_text())
        assert replay["diagnostic"] == int(chosen) and replay["changes"] == len(selected)
        assert replay["selection_sha256"] == sha(lock)
    a,b = masks[chosen],masks[str(ids["geometry"])]
    overlap = {name:int((mask&linear).sum()) for name,mask in (
        ("both",a&b),("selected_only",a&~b),("geometry_only",~a&b),("neither",~a&~b))}
    def turns(mask):
        return dict(zip(ledger.TURNS, np.bincount(rows["turn"][mask], minlength=3).tolist()))
    outcomes = dict(targets=turns(linear), strict_losses=turns((rows["parent"]>=2)&(rows["vertex"]<2)),
                    all=turns(np.ones(len(rows), dtype=bool)))
    gates = checks(reports[chosen]["all"], reports[chosen]["linear"], stress)
    return dict(panel=panel, history=history, centers=n, slots=m, cases=n*m, controls=ids,
                selection_sha256=sha(lock), mask_sha256=hashes, linear_target_overlap=overlap,
                turns=outcomes, gates=gates, by_rule=reports, by_slot=slots)


def adoption(reports, selection):
    assert set(reports)==set(layout.FRESH)
    gates = {"development": selection["candidate"]==selection["diagnostic"]!=0}
    for p in layout.FRESH:
        r = reports[p]
        assert not r["history"] and r["panel"]==p and r["controls"]==controls(selection)
        gates.update({p+"_"+k:v for k,v in r["gates"].items()})
    return dict(parent=2007, candidate=selection["candidate"], gates=gates,
                rule=selection["candidate"] if all(gates.values()) else 0)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("panel", choices=(*layout.FRESH,"adoption"))
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    base = args.receipts
    if args.panel=="adoption":
        assert not args.history
        reports = {p:json.loads((base/(p+".json")).read_text()) for p in layout.FRESH}
        decision = adoption(reports,json.loads((base/"selection.json").read_text()))
        write_json(base/"adoption.json",decision)
        print(decision)
    else:
        report = score(args.folder,args.panel,base,args.history)
        name = ("dev-" if args.history else "")+args.panel
        write_json(base/(name+".json"),report)
        print(name,report["linear_target_overlap"],report["gates"],flush=True)
