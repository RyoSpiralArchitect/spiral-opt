"""Independent recount from the little-endian decision words, including paired variances."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.phase_slope import design

GROUP_BYTES=3104
RECORD_BYTES=104
def decode(word):
    n=word%4;v=(word//4)%4
    flags=word//256
    if flags not in (0,1,2,6,10,14) or n==3 or v==3:raise ValueError("invalid case")
    parent=v if flags%2 else n
    return (n,v,v if word&32 else n,parent,v if flags&4 else parent,v if flags&8 else parent)

def audit(folder,panel,lookup=None):
    expected=json.loads((folder/(panel+".json")).read_text())
    ledger=folder/(panel+".ledger");slopes=folder/(panel+".slopes")
    assert expected["ledger_sha256"]==sha(ledger) and expected["slopes_sha256"]==sha(slopes)
    n=expected["centers"]; groups=n//64
    assert ledger.stat().st_size==groups*GROUP_BYTES
    data=np.memmap(ledger,dtype="<u2",mode="r",shape=(groups,GROUP_BYTES//2))
    # Index both the case state and its position within the 24 matched cells.
    pos=np.arange(24,dtype="i4")*4096
    counts=np.zeros(24*4096,dtype=np.int64)
    changes=defaultdict(Counter)
    digest=hashlib.sha256()
    choice_masks={}
    for i,m in ((3,"exterior"),(4,"fine"),(5,"raw")):
        table=np.zeros(4096,dtype="i2")
        for key in range(4096):
            try: table[key]=decode(key)[i]
            except ValueError: pass
        choice_masks[m]=table
    for start in range(0,groups,512):
        block=data[start:start+512]
        digest.update(block[:,-16:].copy().tobytes())
        words=block[:,:1536].reshape(-1,24)
        counts+=np.bincount((words+pos).ravel(),minlength=len(counts))
        coords=np.nonzero((words&0xc00)!=0)
        if len(coords[0]):
            targets=words[coords]
            for mode,other in (("raw","exterior"),("fine","exterior"),("raw","fine")):
                for label,k in (("strict",2),("coarse",1)):
                    delta=(choice_masks[mode][targets]>=k).astype("i2")-(choice_masks[other][targets]>=k)
                    for i,c,d in zip(coords[0][delta!=0],coords[1][delta!=0],delta[delta!=0]):
                        changes[(int(c)//6,int(c)%6//2,label,mode+"_vs_"+other)][int(i)+start*64]+=int(d)
    assert digest.hexdigest()==expected["group_hashes_sha256"]
    counts=counts.reshape(4,6,4096)
    roles=("native","v","curvature","exterior","fine","raw")
    z=NormalDist().inv_cdf(.995)
    total_eligible=0
    for j,tick in enumerate(design.PHASE_TICKS):
        passed=True
        for fi,fam in enumerate(design.FAMILIES):
            g=expected["phases"][str(tick)]["families"][fam]
            for posn,unit in ((None,g),(0,g["widths"]["0.015"]),(1,g["widths"]["0.06"])):
                w=counts[j,2*fi:2*fi+2].sum(axis=0) if posn is None else counts[j,2*fi+posn]
                m=2 if posn is None else 1
                assert int(w.sum())==unit["cases"]==n*m
                agg=Counter()
                for word in np.flatnonzero(w).tolist():
                    ct=int(w[word]);flags=word>>8
                    if flags&2: assert word&240==112
                    if not word&64 or word&128: assert bool(flags&1)==bool(word&32)
                    agg["distinct"]+=ct*bool(word&16);agg["eligible"]+=ct*bool(flags&2)
                    agg["raw_add"]+=ct*bool(flags&8);agg["fine_add"]+=ct*bool(flags&4)
                    vals=dict(zip(roles,decode(word)))
                    for label,k in (("strict",2),("coarse",1)):
                        for key,value in vals.items():agg[label,key]+=ct*(value>=k)
                        residual=vals["exterior"]<k<=vals["curvature"]
                        agg[label,"residual"]+=ct*residual;agg[label,"residual_eligible"]+=ct*(residual and bool(flags&2))
                        for mode in ("fine","raw"):agg[label,mode,"recovered"]+=ct*(residual and vals[mode]>=k)
                        for left,right in (("raw","exterior"),("fine","exterior"),("raw","fine")):
                            edge=left+"_vs_"+right
                            agg[label,edge,"saved"]+=ct*(vals[left]>=k>vals[right])
                            agg[label,edge,"lost"]+=ct*(vals[left]<k<=vals[right])
                assert agg["eligible"]==unit["eligible"] and agg["distinct"]==unit["distinct"]
                if posn is None:total_eligible+=agg["eligible"]
                for key in ("fine","raw"):assert agg[key+"_add"]==unit["additional_V_offers"][key]
                for label in ("strict","coarse"):
                    ref=unit[label]
                    for key in roles:assert ref["hits"][key]==agg[label,key]
                    for key in ("residual","residual_eligible"):assert ref[key]==agg[label,key]
                    for key in ("fine","raw"):assert ref["recovered"][key]==agg[label,key,"recovered"]
                    for edge,v in ref["comparisons"].items():
                        a,b=agg[label,edge,"saved"],agg[label,edge,"lost"]
                        assert (a,b,a-b)==(v["saved"],v["lost"],v["net"])
                        squares=a+b if posn is not None else sum(ct*ct for ct in changes[(j,fi,label,edge)].values())
                        assert squares==v["center_squares"]
                        gain=(a-b)/(m*n)
                        se=math.sqrt((squares-(a-b)**2/n)/(n*(n-1)))/m
                        assert np.allclose(v["ci99"],[gain-z*se,gain+z*se],rtol=1.e-10,atol=1.e-18)
                        if posn is None and edge=="raw_vs_exterior" and (b>0 or (fam=="linear_well" and label=="strict" and gain-z*se<=0)):passed=False
                        if posn is None and edge=="raw_vs_fine" and fam=="linear_well" and label=="strict" and b:passed=False
        assert passed==expected["phases"][str(tick)]["passed"]
    assert total_eligible==expected["eligible_rows"]==slopes.stat().st_size//RECORD_BYTES
    extra={}
    if lookup:
        results=json.loads((folder/"lookup-confirm-b.json").read_text())["by_phase_ticks"]
        template=json.loads(lookup.read_text())
        matches=Counter()
        sparse=np.fromfile(slopes,dtype=np.dtype([("center","<u4"),("p","u1"),("c","u1"),("code","u1"),("flags","u1"),("geom","<f8",12)]))
        for rec in sparse:
            t=str(design.PHASE_TICKS[rec["p"]]);fam=design.FAMILIES[rec["c"]//2]
            hit=template[t].get(rec["geom"][8:].tobytes().hex())
            matches[t,fam,"known_interval"]+=hit is not None
            if hit and float.fromhex(hit[0])<=rec["geom"][1]<=float.fromhex(hit[1]):
                matches[t,fam,"additional_V"]+=1
                native=int(rec["code"])%4;v=int(rec["code"])//4%4
                for lv,k in (("strict",2),("coarse",1)):
                    matches[t,fam,lv,"saved"]+=v>=k>native
                    matches[t,fam,lv,"lost"]+=v<k<=native
        for t,fs in results.items():
            for fam,u in fs.items():
                for key in ("additional_V","known_interval"):assert matches[t,fam,key]==u[key]
                for lv in ("strict","coarse"):
                    for key in ("saved","lost"):assert matches[t,fam,lv,key]==u[lv][key]
        extra["lookup_counts_verified"]=True
    write_json(folder/(panel+"-audit.json"),dict(centers=n,phase_cases=n*24,groups=groups,eligible_rows=total_eligible,
        group_hashes_sha256=digest.hexdigest(),all_absolute_and_paired_counts_variances_and_gates_verified=True,**extra))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("panel");p.add_argument("--lookup",type=Path)
    a=p.parse_args();audit(a.folder,a.panel,a.lookup)
