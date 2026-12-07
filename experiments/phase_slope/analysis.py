"""Recount paired outcomes, check all sparse geometry and fit the registered A-only diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.flank_gate.study import estimate
from experiments.long_slope import fine, lock
from experiments.phase_slope import design
from experiments.phase_slope.reference import STRIDE, SLOPE

DTYPE=np.dtype([("center","<u4"),("phase","u1"),("cell","u1"),("code","u1"),("flags","u1"),("g","<f8",12)])
MODES=("native","v","curvature","exterior","fine","raw")
COMPARISONS=(("raw","exterior"),("fine","exterior"),("raw","fine"))
LEVELS=(("strict",2),("coarse",1))

def rows(path):
    assert path.stat().st_size % DTYPE.itemsize == 0 and DTYPE.itemsize==SLOPE.size
    a=np.fromfile(path,dtype=DTYPE)
    assert np.all(a["phase"]<4) and np.all(a["cell"]<6) and np.isfinite(a["g"]).all()
    key=a["center"].astype("u8")*24+a["phase"]*6+a["cell"]
    assert np.all(key[1:]>key[:-1])
    assert np.all((a["code"]&240)==112) and np.all((a["flags"]&3)==2)
    norm,raw,l,yl,b,yb,h,yh,n,yn,f,yf=a["g"].T
    inner=np.maximum((yl-yb)/(b-l),(yh-yb)/(h-b))
    assert np.all(inner>0) and np.all((n-b)*(f-n)>0)
    assert np.array_equal(raw,(yf-yn)/np.abs(f-n)/inner)
    assert np.all(np.sign(norm)==np.sign(yf-yn))
    window=lock.RULES["fine"]
    assert np.array_equal((a["flags"]&4)!=0,(norm>fine.edge(window.low))&(norm<=fine.edge(window.high)))
    assert np.array_equal((a["flags"]&8)!=0,(raw>=design.RAW_LOW)&(raw<=design.RAW_HIGH))
    return a

def histograms(path,a):
    groups,tail=divmod(path.stat().st_size,STRIDE)
    assert not tail and groups>0
    data=np.memmap(path,dtype="u1",mode="r",shape=(groups,STRIDE))
    hist=np.zeros((4,6,4096),dtype=np.int64)
    cursor=0;groups_hash=hashlib.sha256()
    for start in range(0,groups,2048):
        block=data[start:start+2048]
        groups_hash.update(block[:,-32:].copy().tobytes())
        score=block[:,:-32].reshape(-1,4,6,2)
        flags,code=score[:,:,:,1],score[:,:,:,0]
        assert np.all(flags<16) and not np.any((flags&1!=0)&(flags&14!=0))
        assert not np.any((code&3)==3) and not np.any(((code>>2)&3)==3)
        i,p,c=np.nonzero(flags&2)
        match=a[cursor:cursor+len(i)]
        assert np.array_equal(i+64*start,match["center"]) and np.array_equal(p,match["phase"]) and np.array_equal(c,match["cell"])
        assert np.array_equal(flags[i,p,c],match["flags"]) and np.array_equal(code[i,p,c],match["code"])
        cursor+=len(i)
        ids=code.astype("u2")|(flags.astype("u2")<<8)
        for p in range(4):
            for c in range(6):
                hist[p,c]+=np.bincount(ids[:,p,c],minlength=4096)
    assert cursor==len(a) and np.all(hist.sum(axis=2)==groups*64)
    return hist,groups*64,groups_hash.hexdigest()

def outcomes(code,flag):
    native=code&3;v=(code>>2)&3
    return {name:np.where(flag&bits,v,native) for name,bits in (("exterior",1),("fine",5),("raw",9))} | {
        "native":native,"v":v,"curvature":np.where(code&32,v,native)}

def clustered(ids,delta):
    use=delta!=0
    if not np.any(use): return 0
    keys=ids[use]; values=delta[use].astype("i8")
    # The two widths of one phase/family/center are adjacent in the sparse stream.
    _,first=np.unique(keys,return_index=True)
    changes=np.add.reduceat(values,first)
    return int(changes@changes)

def counts(weight,n,width_count,sample):
    ids=np.arange(4096)
    code,flag=ids&255,ids>>8
    values=outcomes(code,flag)
    obs=outcomes(sample["code"],sample["flags"])
    def ct(mask): return int(weight[mask].sum())
    result={"cases":int(weight.sum()),"eligible":ct(flag&2!=0),"distinct":ct(code&16!=0),
            "additional_V_offers":{"fine":ct(flag&4!=0),"raw":ct(flag&8!=0)}}
    assert result["cases"]==n*width_count
    for label,k in LEVELS:
        hits={m:q>=k for m,q in values.items()}
        residual=hits["curvature"] & ~hits["exterior"]
        edges={}
        for m,base in COMPARISONS:
            saved=ct(hits[m]&~hits[base]); lost=ct(hits[base]&~hits[m])
            delta=(obs[m]>=k).astype("i2")-(obs[base]>=k).astype("i2")
            assert saved==int(np.count_nonzero(delta>0)) and lost==int(np.count_nonzero(delta<0))
            squares=clustered(sample["center"],delta)
            edges[m+"_vs_"+base]=dict(saved=saved,lost=lost,net=saved-lost,center_squares=squares,
                **estimate(saved-lost,squares,n,width_count))
        result[label]=dict(hits={m:ct(x) for m,x in hits.items()},residual=ct(residual),
            residual_eligible=ct(residual&(flag&2!=0)),recovered={m:ct(residual&hits[m]) for m in ("raw","fine")},
            comparisons=edges)
    return result

def distribution(r):
    return dict(count=len(r),outward_rises=int(np.count_nonzero(r>0)),
                min_p10_median_p90_max=np.quantile(r,[0,.1,.5,.9,1]).tolist() if len(r) else [])

def panel(folder,name):
    a=rows(folder/(name+".slopes"));hist,n,group_hash=histograms(folder/(name+".ledger"),a)
    phases={}
    for pi,tick in enumerate(design.PHASE_TICKS):
        families={}
        for j,family in enumerate(design.FAMILIES):
            subset=a[(a["phase"]==pi)&(a["cell"]//2==j)]
            nv=subset["code"]&3;vv=(subset["code"]>>2)&3
            group=counts(hist[pi,2*j:2*j+2].sum(axis=0),n,2,subset)
            group["widths"]={str(w):counts(hist[pi,2*j+k],n,1,subset[subset["cell"]%2==k])
                             for k,w in enumerate((.015,.06))}
            group["raw_ratios"]={key:distribution(subset["g"][:,1][mask]) for key,mask in (
                ("all",np.ones(len(subset),bool)),("strict_V_opportunities",(nv<2)&(vv==2)),("any_harm",nv>vv))}
            families[family]=group
        linear=families["linear_well"]["strict"]
        criteria=dict(strict_linear_ci_above_zero=linear["comparisons"]["raw_vs_exterior"]["ci99"][0]>0,
            zero_lost_vs_exterior=all(group[lev]["comparisons"]["raw_vs_exterior"]["lost"]==0
                                     for group in families.values() for lev,k in LEVELS),
            retains_fine_strict_linear=linear["comparisons"]["raw_vs_fine"]["lost"]==0)
        phases[str(tick)]=dict(phase=tick/4,families=families,criteria=criteria,passed=all(criteria.values()))
    num=n*24; sep=sum(f["distinct"] for p in phases.values() for f in p["families"].values())
    write_json(folder/(name+".json"),dict(panel=name,centers=n,phase_specific_cases=num,logical_evaluations_per_policy=num*256,
        shared_physical_evaluations=num*256+sep,groups=n//64,group_hashes_sha256=group_hash,eligible_rows=len(a),
        ledger_sha256=sha(folder/(name+".ledger")),slopes_sha256=sha(folder/(name+".slopes")),
        phases=phases,phase_zero_replication=phases["0"]["passed"],
        primary_shifted_phases_passed=all(phases[str(t)]["passed"] for t in design.PHASE_TICKS if t)))
    return a

def keyview(a):
    return np.ascontiguousarray(a["g"][:,8:12]).view("V32").ravel()

def fit(a,dest):
    maps={}
    for p,t in enumerate(design.PHASE_TICKS):
        s=a[(a["phase"]==p)&(a["cell"]//2==0)&((a["code"]&3)<2)&(((a["code"]>>2)&3)==2)]
        table={}
        for key,ratio in zip(keyview(s),s["g"][:,1]):
            name=key.tobytes().hex()
            if name not in table: table[name]=[float(ratio),float(ratio),0]
            row=table[name];row[0]=min(row[0],float(ratio));row[1]=max(row[1],float(ratio));row[2]+=1
        maps[str(t)]={k:[lo.hex(),hi.hex(),ct] for k,(lo,hi,ct) in sorted(table.items())}
    write_json(dest,maps)

def apply_lookup(a,source,dest):
    maps=json.loads(source.read_text());result={}
    for p,t in enumerate(design.PHASE_TICKS):
        s=a[a["phase"]==p];table=maps[str(t)]
        keys=np.frombuffer(b"".join(bytes.fromhex(k) for k in sorted(table)),dtype="V32")
        bounds=np.array([(float.fromhex(table[k][0]),float.fromhex(table[k][1])) for k in sorted(table)])
        all_keys=keyview(s);known=np.zeros(len(s),bool);chosen=known.copy()
        if len(keys):
            j=np.minimum(np.searchsorted(keys,all_keys),len(keys)-1)
            known=keys[j]==all_keys
            chosen=known&(s["g"][:,1]>=bounds[j,0])&(s["g"][:,1]<=bounds[j,1])
        result[str(t)]={}
        for i,f in enumerate(design.FAMILIES):
            domain=(s["cell"]//2==i); native=s["code"]&3;v=(s["code"]>>2)&3
            outcome={"eligible":int(domain.sum()),"known_interval":int((domain&known).sum()),
                     "additional_V":int((domain&chosen).sum())}
            for lev,k in LEVELS:
                right=(native<k)&(v>=k);wrong=(native>=k)&(v<k)
                outcome[lev]=dict(eligible_opportunities=int((domain&right).sum()),unseen_opportunities=int((domain&right&~known).sum()),
                    saved=int((domain&chosen&right).sum()),lost=int((domain&chosen&wrong).sum()))
            result[str(t)][f]=outcome
    write_json(dest,dict(fit_on="confirm-a",applied_to="confirm-b",frozen_lookup_sha256=sha(source),by_phase_ticks=result))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel",choices=design.PANELS)
    p.add_argument("--lookup",type=Path,required=True)
    args=p.parse_args();a=panel(args.data,args.panel)
    if args.panel=="confirm-a":fit(a,args.lookup)
    else:apply_lookup(a,args.lookup,args.data/"lookup-confirm-b.json")
