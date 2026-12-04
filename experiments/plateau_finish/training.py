"""Fit the prespecified plateau grid on the preceding two bilateral panels."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import compressed,sha,write_json
from experiments.plateau_finish import design,extract,geometry as g

DTYPE=np.dtype([("panel","u1"),("center","<u4"),("cell","u1"),("code","u1"),("prefix","u1",(32,)),
                ("values","<f8",(6,g.FIELDS))])
GROUPS=tuple((f,p) for f in design.FAMILIES for p in ("a","b"))
KEYS=("strict_saved","strict_lost","coarse_saved","coarse_lost")


def bitset(mask):
    return int.from_bytes(np.packbits(mask,bitorder="little").tobytes(),"little")


def train(out):
    manifest=json.loads((out/"extraction.json").read_text())
    assert DTYPE.itemsize==extract.SIZE and sha(out/"features.bin")==manifest["features_sha256"]
    rows=np.memmap(out/"features.bin",mode="r",dtype=DTYPE)
    code=rows["code"]
    assert np.all((code&240)==112) and len(rows)==sum(a["eligible_disagreements"] for a in manifest["panels"].values())
    old=code&3
    v=(code>>2)&3
    assert np.all(old!=v)
    tags=[]
    for i in range(3):
        for p in range(2):
            group=(rows["cell"]//2==i)&(rows["panel"]==p)
            tags.append([bitset(group&mask) for k in (2,1) for mask in (((v>=k)&(old<k)),((old>=k)&(v<k)))])
    denominator=[t[0].bit_count() for t in tags[:2]]
    assert denominator==[9087,9281]
    value=rows["values"]
    flats,extents,models={},{},{}
    for side in range(6):
        vals=value[:,side,:]
        cap=vals[:,0]>0.
        for k,n in enumerate(g.LENGTHS):
            f=vals[:,5+k]
            for e in g.TOLERANCES: flats[side,n,e]=bitset(cap&(f>=0.)&(f<=e))
            for d in g.EXTENTS: extents[side,n,d]=bitset(vals[:,11+k]>=d)
        for mod,scope,limit,adv in g.MODELS:
            mask=cap
            if scope is not None:
                ev,eq=vals[:,1+2*scope],vals[:,2+2*scope]
                mask=cap&(ev>=0.)&(ev<=limit)
                if adv: mask=mask&(eq-ev>=adv)
            models[side,mod]=bitset(mask)
    choices=[]
    for rule in (None,*g.rules()):
        selected=0
        if rule is not None:
            accepted=[]
            for pos in (0,3):
                group=0
                for j in range(pos,pos+rule.start-1):
                    group|=flats[j,rule.length,rule.tolerance]&extents[j,rule.length,rule.extent]&models[j,rule.model]
                accepted.append(group)
            a,b=accepted
            selected={"both":a&b,"either":a|b,"toward":a,"away":b}[rule.support]
        tally=[tuple((selected&t).bit_count() for t in label) for label in tags]
        qualifies=all(s[1]==s[3]==0 for s in tally)
        rescued=[t[0] for t in tally[:2]]
        frac=min(Fraction(x,n) for x,n in zip(rescued,denominator,strict=True))
        name=rule.id if rule else "keep-bilateral"
        tie=(rule.start+rule.length,[x[0] for x in g.MODELS].index(rule.model),g.SUPPORT.index(rule.support),
             rule.tolerance,-rule.extent) if rule else (0,0,0,0,0)
        rank=(not qualifies,-frac,-sum(rescued),-sum(x[2] for x in tally[:2]),-sum(x[0] for x in tally[2:]),*tie,name)
        choices.append((rank,rule,tally))
    choices.sort(key=lambda x:x[0])
    with compressed(out/"scores.csv.gz") as f:
        wr=csv.writer(f,lineterminator="\n")
        wr.writerow(["id","qualified","worst_residual_fraction",*(f"{fam}/{panel}/{key}" for fam,panel in GROUPS for key in KEYS)])
        for rank,_,tally in choices:
            wr.writerow([rank[-1],int(not rank[0]),str(-rank[1]),*(e for group in tally for e in group)])
    rank,rule,tally=choices[0]
    with compressed(out/"historical-residuals.csv.gz") as f:
        wr=csv.writer(f,lineterminator="\n")
        wr.writerow(["panel","center","cell","width","rescued","paid_prefix_sha256"])
        mask=(rows["cell"]<2)&(old<2)&(v==2)
        for r in rows[mask]:
            col=int(r["cell"])
            wr.writerow([extract.PANEL_NAMES[r["panel"]],int(r["center"]),col,design.CELLS[col][1],
                         int(g.accepts(rule,r["values"])),bytes(r["prefix"]).hex()])
    num_full=sum(x[0][1]==-1 for x in choices)
    full=[x[2] for x in choices if x[0][1]==-1]
    trade={f"{f}/{p}":{k:[min(val[j][i] for val in full),max(val[j][i] for val in full)]
                       for i,k in enumerate(KEYS)} for j,(f,p) in enumerate(GROUPS)} if full else {}
    here=Path(__file__).resolve().parent
    result=dict(rule=vars(rule) if rule else None,id=rank[-1],candidates=len(choices),qualified=sum(not x[0][0] for x in choices),
        historical_cases=sum(a["cases"] for a in manifest["panels"].values()),feature_rows=len(rows),
        residual_denominators=denominator,prior_linear_recovered=[6584,6766],worst_residual_fraction=str(-rank[1]),
        unrestricted_worst_residual_fraction=str(max(-x[0][1] for x in choices)),all_residual_recovered_rules=num_full,
        all_residual_recovered_qualifiers=sum(x[0][1]==-1 and not x[0][0] for x in choices),full_recovery_tradeoffs=trade,
        effects={f"{f}/{p}":dict(zip(KEYS,group,strict=True)) for (f,p),group in zip(GROUPS,tally,strict=True)},
        features_sha256=manifest["features_sha256"],files={f:sha(out/f) for f in ("extraction.json","scores.csv.gz","historical-residuals.csv.gz")},
        sources={n:sha(here/n) for n in ("geometry.py","design.py","PROTOCOL.md","extract.py","training.py")})
    write_json(out/"selection.json",result)
    print(result["id"],result["qualified"],result["worst_residual_fraction"],result["effects"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    train(p.parse_args().out)
