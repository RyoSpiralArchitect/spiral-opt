"""Screen the registered branches on the old panels and lock one before fresh draws."""
import argparse
from fractions import Fraction
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.measured_v import data, design

TRANSFER=("amplitude","depth","independent")
TARGETS=("primary",*TRANSFER)


def table(path,challenge=False):
    a,w,s=data.histogram(path,challenge)
    return a,w,{name:np.isin(s,ids) for name,ids in data.slots().items()}


def tally(idx,ordinary,challenge):
    out={}
    for panel in design.PANELS:
        a,w,mask=ordinary[panel]
        cat,use,corr=data.choose(a,idx)
        ret=np.where(use,a["return"],a["parent"])
        gains={k:int(w[m] @ ((cat[m]>=2).astype("i8")-(a["parent"][m]>=2))) for k,m in mask.items()}
        movement={k:int(w[m] @ ((cat[m]>=2).astype("i8")-(ret[m]>=2))) for k,m in mask.items()}
        def losses(v,old,counts):
            return [int(counts[(v<g)&(old>=g)].sum()) for g in (1,2)]
        ordinary_lost=losses(cat,a["parent"],w)
        c,h,masks=challenge[panel]
        result,_,_=data.choose(c,idx)
        # The historical nominal challenge spans all three primary phases.
        witness={k:[int(h[m&(result>=2)].sum()),int(h[m].sum())] for k,m in masks.items() if k!="nominal"}
        out[panel]=dict(strict_net=gains,correction_net=movement,
                        ordinary_lost=ordinary_lost,challenge_lost=losses(result,c["parent"],h),
                        witness=witness,reserved=int(w[use].sum()),corrected=int(w[corr].sum()))
    return out


def choose(records):
    def benefit(r):
        return all(all(z["strict_net"][p]>0 for p in TARGETS) and z["correction_net"]["primary"]>0 and
                   sum(z["correction_net"][p] for p in TRANSFER)>0 for z in r["panels"].values())
    def loss(r):
        return sum(sum(z["ordinary_lost"])+sum(z["challenge_lost"]) for z in r["panels"].values())
    def rank(r):
        p=list(r["panels"].values())
        share=lambda z,k:Fraction(*z["witness"][k]) if z["witness"][k][1] else Fraction(0)
        return (min(share(z,"primary") for z in p),min(share(z,k) for z in p for k in TRANSFER),
                sum(z["strict_net"][k] for z in p for k in TARGETS),
                sum(z["correction_net"][k] for z in p for k in TARGETS),
                -sum(z["reserved"] for z in p),-r["id"])
    moves=[r for r in records if r["id"] and design.RULES[r["id"]][4]]
    positive=[r for r in moves if benefit(r)]
    eligible=[r for r in positive if loss(r)==0]
    partial=[r for r in moves if any(z["correction_net"][k]>0 for z in r["panels"].values() for k in TARGETS)]
    winner=max(eligible,key=rank)["id"] if eligible else 0
    diag=winner or max(positive or partial or moves,key=lambda r:(-loss(r),*rank(r)))["id"]
    s,d,b,cap,act=design.RULES[diag]
    return dict(candidate=winner,diagnostic=diag,return_control=design.control(diag),
                alternative=design.RULES.index((s,d,b,cap,3-act)),rule=design.RULES[diag],
                eligible_corrections=len(eligible),corrections_passing_benefit=len(positive),
                lossless_corrections=sum(loss(r)==0 for r in moves),record=records[diag])


def screen(streams,out):
    ordinary={p:table(streams/"dev"/(p+".codes")) for p in design.PANELS}
    challenge={p:table(streams/"challenge"/(p+".cases"),True) for p in design.PANELS}
    for p in design.PANELS:
        assert ordinary[p][1].sum()==design.DEVELOPMENT_CENTERS*data.SLOTS
    records=[dict(id=k,panels=tally(k,ordinary,challenge)) for k in range(len(design.RULES))]
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"development.json",dict(policies=len(records),ordinary_centers_per_panel=design.DEVELOPMENT_CENTERS,
               challenge_rows={p:int(challenge[p][1].sum()) for p in design.PANELS},candidates=records))
    selected=choose(records)
    selected["development_sha256"]=sha(out/"development.json")
    write_json(out/"selection.json",selected)
    print(selected,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("streams",type=Path);parser.add_argument("out",type=Path)
    args=parser.parse_args();screen(args.streams,args.out)
