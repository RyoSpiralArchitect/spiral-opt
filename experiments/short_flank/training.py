"""Exhaustive registered short-side sweep over both published historical panels."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import compressed,sha,write_json
from experiments.short_flank import design,extract,geometry as g

DTYPE=np.dtype([("panel","u1"),("center","<u4"),("cell","u1"),("code","u1"),("prefix","u1",(32,)),
    ("status","u1"),("long_side","u1"),("long_span","<f8"),("short_span","<f8"),("long_slope","<f8"),("short_slope","<f8"),
    ("runs","<f8",(g.MAX_DEPTH,4))])
GROUPS=tuple((f,p) for f in design.FAMILIES for p in ("a","b"))
KEYS=("strict_saved","strict_lost","coarse_saved","coarse_lost")


def bits(mask):
    return int.from_bytes(np.packbits(mask,bitorder="little").tobytes(),"little")


def profile(r):
    return g.Profile(int(r["status"]),int(r["long_side"]),*(float(r[k]) for k in ("long_span","short_span","long_slope","short_slope")),
                     r["runs"] if r["status"]==4 else ())


def train(root):
    manifest=json.loads((root/"extraction.json").read_text())
    assert DTYPE.itemsize==manifest["record_bytes"] and sha(root/"features.bin")==manifest["features_sha256"]
    data=np.memmap(root/"features.bin",mode="r",dtype=DTYPE)
    assert len(data)==sum(x["disagreements"] for x in manifest["panels"].values())
    code=data["code"];p=code&3;v=code>>2&3
    assert np.all(code//16==7) and np.all(p!=v)
    weights=[]
    for i in range(3):
        for j in range(2):
            use=(data["cell"]//2==i)&(data["panel"]==j)
            weights.append(tuple(bits(use&mask) for t in (2,1) for mask in ((v>=t)&(p<t),(p>=t)&(v<t))))
    den=[w[0].bit_count() for w in weights[:2]]
    assert den==[11275,11457]
    eligible=data["status"]==4
    extents,slopes,levels={},{},{}
    for d in range(2,g.MAX_DEPTH+1):
        span,slope,own,common=data["runs"][:,d-1,:].T
        for units,reach in g.REACHES:
            target=reach if units=="half" else reach*data["long_span"]
            extents[d,units,reach]=bits(eligible&(data["short_span"]<target)&(span>=target))
        for tol in g.SLOPES: slopes[d,tol]=bits((slope>=0)&(slope<=tol))
        for kind,drift in g.GUARDS:
            ok=eligible if kind=="none" else ((own if kind=="own" else common)<=drift)
            levels[d,kind,drift]=bits(ok)
    cache={}; ranking=[]
    def add(rule,mask):
        if mask not in cache: cache[mask]=[tuple((mask&w).bit_count() for w in group) for group in weights]
        counts=cache[mask]
        ok=all(x[1]==x[3]==0 for x in counts)
        hit=[x[0] for x in counts[:2]]
        worst=min(Fraction(a,b) for a,b in zip(hit,den,strict=True))
        name=rule.id if rule else "keep-plateau"
        tie=(rule.depth,g.MODES.index(rule.mode),g.GUARDS.index((rule.guard,rule.drift)),rule.tolerance,
             int(rule.units=="long"),-rule.reach) if rule else (0,0,0,0.,0,0.)
        key=(not ok,-worst,-sum(hit),-sum(x[2] for x in counts[:2]),-sum(x[0] for x in counts[2:]),
             -sum(x[2] for x in counts[2:]),*tie,name)
        ranking.append((key,rule,counts))
    add(None,0)
    for units,reach in g.REACHES:
        for tol in g.SLOPES:
            for kind,drift in g.GUARDS:
                cumulative=0
                for d in range(2,g.MAX_DEPTH+1):
                    picked=extents[d,units,reach]&slopes[d,tol]&levels[d,kind,drift]
                    cumulative|=picked
                    if d in g.DEPTHS:
                        for mode,mask in (("exact",picked),("up-to",cumulative)):
                            add(g.Rule(d,mode,units,reach,tol,kind,drift),mask)
    ranking.sort(key=lambda item:item[0])
    with compressed(root/"scores.csv.gz") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["id","qualified","worst_remaining_fraction",*(f"{fam}/{rep}/{k}" for fam,rep in GROUPS for k in KEYS)])
        for key,_,counts in ranking:
            w.writerow([key[-1],int(not key[0]),str(-key[1]),*(x for group in counts for x in group)])
    key,rule,counts=ranking[0]
    ceilings={}
    linear=(data["cell"]<2)&(v==2)&(p<2)
    with compressed(root/"historical-residuals.csv.gz") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["panel","center","cell","anchor","long_side","long_span","short_span","accepted_intervals","paid_prefix_sha256"])
        for r in data[linear]:
            prof=profile(r)
            w.writerow([extract.NAMES[r["panel"]],int(r["center"]),int(r["cell"]),g.STATUS[prof.status],prof.long_side,
                       prof.long_span,prof.short_span,g.decision(rule,prof),bytes(r["prefix"]).hex()])
    for i,n in enumerate(extract.NAMES):
        m=linear&(data["panel"]==i)
        ceilings[n]={s:int(np.count_nonzero(m&(data["status"]==j))) for j,s in enumerate(g.STATUS)}
    frontier={}
    for d in g.DEPTHS:
        best=next((item for item in ranking if item[1] and item[1].depth==d and not item[0][0]),None)
        if best: frontier[str(d)]=dict(id=best[1].id,recovered=[s[0] for s in best[2][:2]])
    here=Path(__file__).resolve().parent
    result=dict(id=key[-1],rule=vars(rule) if rule else None,rules=len(ranking),qualified=sum(not k[0] for k,_,_ in ranking),
          cases=sum(p["cases"] for p in manifest["panels"].values()),disagreements=len(data),historical_residuals=den,
          old_cumulative_recovery=[20103,20058],effects={f"{f}/{r}":dict(zip(KEYS,a,strict=True)) for (f,r),a in zip(GROUPS,counts,strict=True)},
          worst_fraction=str(-key[1]),unrestricted_worst_fraction=str(max(-row[0][1] for row in ranking)),
          anchor_counts=ceilings,best_qualified_by_max_depth=frontier,features_sha256=manifest["features_sha256"],
          files={n:sha(root/n) for n in ("scores.csv.gz","historical-residuals.csv.gz","extraction.json")},
          sources={n:sha(here/n) for n in ("PROTOCOL.md","design.py","geometry.py","extract.py","training.py")})
    write_json(root/"selection.json",result)
    print(result["id"],result["qualified"],result["worst_fraction"],result["effects"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    train(p.parse_args().output)
