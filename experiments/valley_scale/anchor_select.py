"""Rank independent trough estimators on the historical feature bytes only."""
import argparse
from fractions import Fraction
from pathlib import Path
import numpy as np

from experiments.affine_finish.common import sha,write_json
from experiments.valley_scale import anchors,data

def extra(path,count):
    bits=np.fromfile(path,dtype="<f8").reshape(-1,5)
    assert len(bits)==count and np.isfinite(bits).all() and np.all(bits>=0.)
    return bits

def select(folder):
    aa=[];bb=[];hashes={}
    for panel in ("confirm-a","confirm-b"):
        features=folder/("dev-"+panel+".features")
        source=folder/("dev-"+panel+".anchors")
        a=data.rows(features,24)
        aa.append(a);bb.append(extra(source,len(a)))
        for p in (features,source):hashes[p.name]=sha(p)
    group=np.concatenate([i*4+s["slot"]//6 for i,s in enumerate(aa)])
    a=np.concatenate(aa);feat=np.concatenate(bb).T
    native=a["code"]&3;vertex=(a["code"]>>2)&3
    linear=a["slot"]%6<2;pos=linear&(native<2)&(vertex==2);coarse=linear&(native<1)&(vertex>=1)
    harm=native>vertex;tot=np.bincount(group[pos],minlength=8)
    assert tot.tolist()==[1528,1101,1124,1114,1463,1101,1097,1129]
    rows=[];ranks=[];grid=list(anchors.candidates())
    for i,(cols,tol) in enumerate(grid):
        mask=anchors.accepts((cols,tol),feat) if cols else np.zeros(len(a),bool)
        gain=np.bincount(group[pos&mask],minlength=8).tolist()
        loss=np.bincount(group[harm&mask],minlength=8).tolist()
        ncoarse=int((coarse&mask).sum());offers=int(mask.sum())
        ranks.append((not any(loss),min(Fraction(v,int(t)) for v,t in zip(gain,tot)),sum(gain),ncoarse,-offers,-i))
        rows.append(dict(id=i,estimators=[anchors.NAMES[k] for k in cols],threshold=tol,strict_saved=gain,
                         losses_either_threshold=loss,coarse_saved=ncoarse,offers=offers))
    def best(choices):
        return max([0]+[i for i in choices if ranks[i][0]],key=ranks.__getitem__)
    selection=dict(primary=best(range(len(grid))),champions={name:best([i for i,(cols,_) in enumerate(grid) if cols==(k,)])
        for k,name in enumerate(anchors.NAMES)},eligible_strict=tot.tolist(),rule_count=len(grid),source_sha256=hashes)
    winner=rows[selection["primary"]]
    selection.update(estimators=winner["estimators"],threshold=winner["threshold"])
    write_json(folder/"anchor-development.json",dict(candidates=rows))
    write_json(folder/"anchor-selection.json",selection)
    print(selection["primary"],selection["estimators"],selection["threshold"],sum(winner["strict_saved"]),selection["champions"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);select(p.parse_args().folder)
