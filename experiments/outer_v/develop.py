"""Freeze the three-threshold loss gate, exact paired ranking and all named comparisons."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.outer_v import HERE, design, layout, matrix


def rank(tables):
    combined = sum(tables.values())
    panels = list(layout.PANELS)
    denominators = [int(tables[p][1,4]) for p in panels]
    assert all(denominators)
    recoveries = np.column_stack([tables[p][:,4] for p in panels])
    worst = [min(Fraction(int(x),y) for x,y in zip(row,denominators)) for row in recoveries]
    losses = combined[:,1:4].sum(1)
    count = recoveries.sum(1)
    def order(i):
        rule = design.RULES[i]
        return (-worst[i],-count[i],rule.prior[0]!="none",rule.complexity(),combined[i,0],i)
    def choose(pool):
        positive = [i for i in pool if worst[i]>0]
        safe = [i for i in positive if losses[i]==0]
        winner = min(safe,key=order) if safe else min(positive or pool,key=lambda i:(losses[i],*order(i)))
        return dict(rule=winner,tested=len(pool),positive=len(positive),qualified=len(safe),
                    qualified_at_90=sum(worst[i]>=Fraction(9,10) for i in safe))
    ids = list(range(1,len(design.RULES)))
    all_rules = choose(ids)
    geo = choose([i for i in ids if design.RULES[i].prior[0]=="none"])
    calibration = choose([i for i in ids if design.RULES[i].prior[0]!="none" and design.RULES[i].complexity()==1])
    i = all_rules["rule"]
    controls = dict(parent=0,open=1,diagnostic=i,geometry=geo["rule"],calibration=calibration["rule"],
                    flip=design.matched(1,turn="flip"),same=design.matched(1,turn="same"))
    for name,value in vars(design.RULES[1]).items():
        controls["without_"+name] = design.matched(i,**{name:value})
    details = {}
    for j in sorted(set(controls.values())):
        details[str(j)] = dict(policy=vars(design.RULES[j]) if j else None,minimum=str(worst[j]),
                               recovered=recoveries[j].tolist(),changed=int(combined[j,0]),
                               losses=combined[j,1:4].tolist(),by_panel={p:t[j].tolist() for p,t in tables.items()})
    return dict(candidate=i if all_rules["qualified"] else 0,diagnostic=i,controls=controls,
                sweep=all_rules,geometry=geo,calibration=calibration,main_denominators=denominators,
                columns=matrix.COLUMNS,details=details)


def run(folder,receipts,out):
    inputs = {p:matrix.load(folder,p,receipts,True)[0] for p in layout.FRESH}
    tables = {p:matrix.table(a) for p,a in inputs.items()}
    selection = rank(tables)
    for p,rows in inputs.items():
        for i in sorted(set(selection["controls"].values())):
            use = matrix.use(rows,i)
            assert int(use.sum())==tables[p][i,0]
            assert ((rows["parent"]<2)&(rows["vertex"]>=2)&(rows["slot"]%6<2)&use).sum()==tables[p][i,4]
    # One row per ID, with each panel's eight counts in layout.FRESH order.
    grid = np.column_stack(list(tables.values()))
    dest = out/"development.csv"
    header = ",".join(p+"_"+k for p in tables for k in matrix.COLUMNS)
    with dest.open("w") as stream:
        stream.write("id,"+header+"\n")
        for i,row in enumerate(grid.tolist()):
            stream.write(str(i)+","+",".join(map(str,row))+"\n")
    selection.update(development_sha256=sha(dest),protocol_sha256=sha(HERE/"PROTOCOL.md"),
                     design_sha256=sha(HERE/"design.py"),parent_sha256=sha(HERE.parent/"offset_v/results/run.json"),
                     inputs={p:sha(folder/(p+".obs")) for p in layout.FRESH})
    write_json(out/"selection.json",selection)
    print(selection["sweep"],selection["controls"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("receipts",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    run(a.folder,a.receipts,a.out)
