"""Recheck every historical candidate and the frozen ranking using dense numeric rows."""
import argparse
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path

import numpy as np
from experiments.affine_finish.common import write_json
from experiments.veto_finish import design,geometry,lock


def read(path):
    with gzip.open(path,"rt") as f:
        return list(csv.DictReader(f))


def check():
    lock.verify()
    folder=Path(__file__).with_name("results")/"training"
    saved=json.loads((folder/"selection.json").read_text())
    features=read(folder/"features.csv.gz")
    records=read(folder/"scores.csv.gz")
    grid={geometry.label(terms):terms for terms in geometry.rules()}
    assert len(grid)==len(records) and set(grid)=={r["rule"] for r in records}
    names=list(design.PANELS)
    codes=np.array([names.index(row["panel"]) for row in features])
    first=np.array([int(row["strict"]) for row in features])
    second=np.array([int(row["coarse"]) for row in features])
    cols={key:np.array([float(row[key]) for row in features]) for key in geometry.METRICS}
    ranks=[]
    for row in records:
        terms=grid[row["rule"]]
        active=np.full(len(codes),bool(terms))
        for key,op,t in terms:
            active &= (cols[key]>=t if op=="ge" else cols[key]<=t)
        counts = [np.bincount(codes[active & (outcome==direction)],minlength=len(names))
                  for outcome in (first,second) for direction in (1,-1)]
        fraction=[]; missed=harm=net=coarse=0
        for j,name in enumerate(names):
            a,b,c,d=(int(v[j]) for v in counts)
            assert [a,b,c,d]==[int(row[name+"/"+k]) for k in ("strict_saved","strict_lost","coarse_saved","coarse_lost")]
            if name.startswith("familiar"):
                op=int(((codes==j)&(first>0)).sum())
                fraction.append(Fraction(a-b,op))
                net+=a-b; coarse+=c-d; missed+=int(a<=b)+int(c<d)
            else:
                missed+=int(b>0)+int(d>0); harm+=b+d
        assert (missed,harm,net,coarse,str(min(fraction)))==(int(row["missed"]),int(row["control_losses"]),
                    int(row["net_strict"]),int(row["net_coarse"]),row["worst_fraction"])
        ranks.append((missed,harm,-min(fraction),-net,-coarse,len(terms),row["rule"]))
    assert ranks==sorted(ranks) and ranks[0][-1]==lock.RULE_ID
    qualified=sum(row[0]==0 for row in ranks)
    assert qualified==saved["qualified_rules"]
    return dict(rows=len(features),rules=len(records),qualified=qualified,selected=lock.RULE_ID,all_counts_and_ranks_verified=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    write_json(p.parse_args().output,check())
