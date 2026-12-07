"""Lock one off-center estimator and its union with the first-generation champion."""
import argparse
from fractions import Fraction
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.valley_scale import data,rules,shoulder

def extra(path,count):
    v=np.fromfile(path,dtype="<f8").reshape(-1,12)
    assert len(v)==count and np.isfinite(v).all() and np.all(v>=0)
    return v


def select(folder):
    aa=[];vv=[];hashes={}
    for p in ("confirm-a","confirm-b"):
        a=data.rows(folder/("dev-"+p+".features"),24)
        f=folder/("dev-"+p+".wings")
        vv.append(extra(f,len(a)));aa.append(a);hashes[f.name]=sha(f)
    group=np.concatenate([i*4+s["slot"]//6 for i,s in enumerate(aa)])
    a=np.concatenate(aa); wings=np.concatenate(vv).T;nv=a["code"]&3;v=(a["code"]>>2)&3
    lin=a["slot"]%6<2;pos=lin&(nv<2)&(v==2);coarse=lin&(nv<1)&(v>=1);harm=nv>v
    total=np.bincount(group[pos],minlength=8)
    def assess(mask):
        gain=np.bincount(group[pos&mask],minlength=8).tolist()
        lost=np.bincount(group[harm&mask],minlength=8).tolist()
        return dict(strict_saved=gain,losses_either_threshold=lost,coarse_saved=int((coarse&mask).sum()),offers=int(mask.sum()))
    def mask_for(rule):
        return shoulder.accepts(rule,wings) if rule else np.zeros(len(a),bool)
    rows=[];ranks=[];choices=list(shoulder.candidates())
    for i,rule in enumerate(choices):
        row=assess(mask_for(rule))
        saved=row["strict_saved"]
        ranks.append((not any(row["losses_either_threshold"]),min(Fraction(x,int(y)) for x,y in zip(saved,total)),
                      sum(saved),row["coarse_saved"],-row["offers"],-i))
        rows.append(dict(id=i,rule=rule,**row))
    winner=max((i for i,r in enumerate(ranks) if r[0]),key=ranks.__getitem__)
    prior,cal=rules.locked("selected")
    union=assess(mask_for(choices[winner]) | data.picks(prior,a,cal))
    locked=dict(primary=winner,rule=choices[winner],integrate=not any(union["losses_either_threshold"]),
                integrated=union,rule_count=len(choices),source_sha256=hashes,eligible_strict=total.tolist())
    write_json(folder/"shoulder-development.json",dict(candidates=rows))
    write_json(folder/"shoulder-selection.json",locked)
    print(winner,choices[winner],sum(rows[winner]["strict_saved"]),union)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);select(p.parse_args().folder)
