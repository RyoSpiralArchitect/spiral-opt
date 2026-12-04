"""Independently rescore the entire frozen threshold grid from the paid-prefix features."""
import argparse
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import write_json
from experiments.bilateral_finish import design, geometry, lock


def read(path):
    with gzip.open(path,"rt") as f:
        return list(csv.DictReader(f))


def audit(output):
    lock.verify()
    root=Path(__file__).with_name("results")/"training"
    features=read(root/"features.csv.gz")
    scores=read(root/"scores.csv.gz")
    lookup={r["id"]:r for r in scores}
    choices={x.id:x for x in geometry.rules()}
    choices["keep-veto"]=None
    assert len(choices)==len(scores)==13421 and set(choices)==set(lookup)
    groups=[(f,rep) for f in design.FAMILIES for rep in ("a","b")]
    group=np.array([groups.index((row["family"],row["panel"][-1])) for row in features])
    values={(m,d,s):np.array([float(row[f"{m}{d}_{s}"]) for row in features])
            for m,d in geometry.SPECS for s in ("toward","away")}
    keys=("strict_saved","strict_lost","coarse_saved","coarse_lost")
    labels={key:np.array([int(row[key]) for row in features]) for key in ("strict","coarse")}
    ranking=[]
    full=[]
    for name,rule in choices.items():
        mask=np.zeros(len(features),dtype=bool)
        if rule:
            x=values[rule.model,rule.toward_depth,"toward"]
            y=values[rule.model,rule.away_depth,"away"]
            if rule.ordered:
                x,y=np.minimum(x,y),np.maximum(x,y)
            mask=(x>=rule.a)&(y>=rule.b)
        expected=lookup[name]
        tally=[]
        for level in ("strict","coarse"):
            for sign in (1,-1):
                tally.append(np.bincount(group[mask&(labels[level]==sign)],minlength=6))
        strict_s,strict_l,coarse_s,coarse_l=tally
        strict=strict_s-strict_l
        coarse=coarse_s-coarse_l
        for col,(family,rep) in enumerate(groups):
            for key,stat in zip(keys,tally,strict=True):
                assert int(expected[f"{family}/{rep}/{key}"])==stat[col]
        allowed=(not np.any(strict_l[:2]) and not np.any(coarse_l[:2])
                 and np.all(strict[2:]>=0) and np.all(coarse[2:]>=0))
        fraction=min(Fraction(int(strict[0]),24),Fraction(int(strict[1]),30))
        assert int(allowed)==int(expected["qualified"]) and fraction==Fraction(expected["worst_linear_fraction"])
        if fraction==1:
            full.append((name,tuple(int(x) for x in strict[2:]),tuple(int(x) for x in coarse[2:])))
        key=(not allowed,-fraction,-int(strict[:2].sum()),int(strict_l[2:4].sum()),int(strict_l[4:].sum()),
             -int(coarse[:2].sum()),-int(strict[2:].sum()),rule.toward_depth+rule.away_depth if rule else 0,
             geometry.MODELS.index(rule.model) if rule else 0,int(bool(rule and not rule.ordered)),name)
        ranking.append(key)
    ranking.sort()
    assert [r[-1] for r in ranking]==[r["id"] for r in scores]
    assert ranking[0][-1]==lock.RULE_ID and not lookup[lock.RULE_ID]["qualified"]=="0"
    ids=json.loads((root/"historical-linear.json").read_text())
    opportunities={(r["panel"],int(r["center"]),int(r["cell"])):r for r in features
                   if r["family"]=="linear_well" and r["strict"]=="1"}
    assert len(ids)==len(opportunities)==54
    totals={}
    for item in ids:
        row=opportunities.pop((item["panel"],item["center"],item["cell"]))
        p,q=(float(row[f"apex1_{s}"]) for s in ("toward","away"))
        selected=min(p,q)>=2**-20 and max(p,q)>=1-2**-20
        assert selected==item["recovered"] and item["both_positive"] and item["prefix_sha256"]==row["prefix_sha256"]
        tally=totals.setdefault(item["panel"],[0,0])
        tally[0]+=selected
        tally[1]+=1
    details={}
    for pos,(f,rep) in enumerate(groups[2:]):
        details[f"{f}/{rep}"]={key:dict(min=min(x[k][pos] for x in full),max=max(x[k][pos] for x in full))
                               for k,key in ((1,"strict_net_vs_veto"),(2,"coarse_net_vs_veto"))}
    write_json(output,dict(rules=len(ranking),qualified=sum(not x[0] for x in ranking),selected=ranking[0][-1],
               historical_linear_recovered_and_available=totals,all_linear_recovered_rules=len(full),
               all_linear_and_all_preservation_rules=sum(not x[0] and x[1]==-1 for x in ranking),
               net_ranges_for_full_linear_recovery=details))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    audit(p.parse_args().output)
