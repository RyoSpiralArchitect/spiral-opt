"""Rank registered windows using exact paired development counts."""
import argparse
import csv
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from experiments.affine_finish.common import compressed,sha,write_json
from experiments.inner_band import design,geometry as g
from experiments.inner_band.evidence import PREVIOUS,ROW

DTYPE=np.dtype([("center","<u4"),("cell","u1"),("code","u1"),("prefix","u1",(32,)),("points","<f8",(5,2)),
                ("native_x","<f8"),("v_x","<f8"),("native_y","<f8"),("v_y","<f8"),
                ("native_gap","<f8"),("v_gap","<f8"),("initial_short","<f8"),("long","<f8"),("span","<f8"),
                ("shape","<f8",(10,))])
GROUPS=tuple((f,p) for f in design.FAMILIES for p in ("a","b"))
COLUMNS=("strict_saved","strict_lost","coarse_saved","coarse_lost")


def rows(path):
    assert DTYPE.itemsize==ROW.size and path.stat().st_size%ROW.size==0
    return np.fromfile(path,dtype=DTYPE)


def bits(mask):
    return int.from_bytes(np.packbits(mask,bitorder="little").tobytes(),"little")


def rank_key(name,rule,counts,expanded_losses,den):
    valid=expanded_losses==0 and not any(c[1] or c[3] for c in counts)
    linear=[c[0] for c in counts[:2]]
    frac=min(Fraction(n,d) for n,d in zip(linear,den,strict=True))
    widths=[w.high-w.low for w in rule]
    return (not valid,-frac,-sum(linear),-sum(c[2] for c in counts[:2]),-sum(c[0] for c in counts[2:]),
            -sum(c[2] for c in counts[2:]),len(rule),-min(widths,default=0),-sum(widths),name!="parent",name)


def train(folder):
    data=[];partition=[];evidence={};den=[]
    for j,panel in enumerate(design.PANELS):
        info=json.loads((folder/(panel+"-evidence.json")).read_text())
        file=folder/(panel+".features")
        assert sha(file)==info["features_sha256"]
        record=rows(file)
        assert len(record)==info["counts"]["band"]
        effect=(record["code"]&3)!=(record["code"]>>2&3)
        data.append(record[effect]);partition.append(np.full(effect.sum(),j,dtype=np.uint8))
        evidence[panel]=info
        old=json.loads((PREVIOUS/(panel+".json")).read_text())["groups"]["linear_well"]["strict"]
        den.append(old["still_missed"])
    write_json(folder/"extraction.json",evidence)
    data=np.concatenate(data);partition=np.concatenate(partition)
    fields=(*data["shape"].T,(data["span"]-6.5)/.5)
    parent=data["code"]&3;v=data["code"]>>2&3
    weights=[]
    for i in range(3):
        for j in range(2):
            m=(data["cell"]//2==i)&(partition==j)
            weights.append(tuple(bits(m&test) for k in (2,1) for test in ((v>=k)&(parent<k),(parent>=k)&(v<k))))
    loss=bits(((parent>=1)&(v<1))|((parent>=2)&(v<2)))
    all_rows=(1<<len(data))-1
    special={}
    def window(w,expanded):
        key=(w,expanded)
        if key in special:
            return special[key]
        a=fields[w.field];lo,hi=w.bounds(expanded)
        mask=bits((a>=lo)&((a<hi)|((hi==1.)&(a==1.))))
        if w.high-w.low in (g.GRID//4,g.GRID//8):
            special[key]=mask
        return mask
    def mask(name,rule,expanded):
        value=0 if name=="parent" else all_rows
        for w in rule:
            value &= window(w,expanded)
        return value
    selected={}
    for grid,exterior in (("inner",False),("exterior",True)):
        ranked=[];memo={}
        for name,rule in g.rules(exterior):
            exact=mask(name,rule,False);enlarged=mask(name,rule,True)
            if exact not in memo:
                memo[exact]=tuple(tuple((exact&w).bit_count() for w in ct) for ct in weights)
            counts=memo[exact];cost=(loss&enlarged).bit_count()
            key=rank_key(name,rule,counts,cost,den)
            ranked.append((key,rule,counts,cost))
        ranked.sort(key=lambda entry:entry[0])
        with compressed(folder/(grid+"-scores.csv.gz")) as out:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(["id","qualified","worst_fraction","expanded_loss_cases",*(f"{f}/{p}/{c}" for f,p in GROUPS for c in COLUMNS)])
            for key,rule,ct,cost in ranked:
                writer.writerow([key[-1],int(not key[0]),str(-key[1]),cost,*(n for line in ct for n in line)])
        key,rule,ct,cost=ranked[0]
        selected[grid]=dict(id=key[-1],windows=[asdict(w) for w in rule],qualified=sum(not x[0][0] for x in ranked),
            rules=len(ranked),distinct_masks_on_disagreements=len(memo),worst_fraction=str(-key[1]),expanded_loss_cases=cost,
            effects={f"{f}/{p}":dict(zip(COLUMNS,values,strict=True)) for (f,p),values in zip(GROUPS,ct,strict=True)})
        print(grid,selected[grid],flush=True)
    here=Path(__file__).parent
    result=dict(selected=selected,historical_residuals=den,threshold_disagreements_in_band=len(data),
                files={n:sha(folder/n) for n in ("inner-scores.csv.gz","exterior-scores.csv.gz","extraction.json")},
                sources={n:sha(here/n) for n in ("PROTOCOL.md","geometry.py","design.py","training.py","scan.cpp","evidence.py")})
    write_json(folder/"selection.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path)
    train(p.parse_args().folder)
