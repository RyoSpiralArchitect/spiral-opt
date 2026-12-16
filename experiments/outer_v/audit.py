"""An independent recount from slopes, grades and the public byte streams.

Compute the grid with reverse cumulative histograms. No solver rule object,
selection function, policy mask or packed-row reader is used here.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.offset_v.audit import domains

PANELS = ("stress-a","stress-b","confirm-a","confirm-b")
LEVELS = ("coarse","strict","ultra")
SHAPE = (3,7,7,7,6,5)


def read(path):
    return json.loads(path.read_text())


def observations(path):
    row = np.fromfile(path,dtype="<u4,u1,u1,u1,u1,14<f8")
    center,slot,p,v,turn,x = [row[k] for k in row.dtype.names]
    first,second,l,r,L,R = x[:,:6].T
    assert (np.minimum.reduce([l,r,first,second])>0).all() and np.isfinite(x).all()
    flip = (first>second) != (l>r)
    assert np.array_equal(turn,np.where((first==second)|(l==r),0,np.where(flip,1,2)))
    a,b = np.maximum(l,r),np.minimum(l,r)
    A,B = np.where(l>=r,L,R),np.where(l>=r,R,L)
    assert np.array_equal(x[:,6:10],np.stack([abs(A/a),(B-b)/a,abs(B/a-1),(a-b)/a],axis=1))
    for grade,gap in zip((p,v),x[:,12:14].T,strict=True):
        assert np.array_equal(grade,np.sum(gap[:,None]<=[.01,.001,1e-8],axis=1))
    return center,slot,p,v,turn,x


def levels(x):
    # The largest qualifying index on each axis, with zero meaning unrestricted.
    out = []
    for field,sign,thresholds in (
        (6,-1,(1/8,1/32,1/128,1/512,2**-16,0)),
        (7,1,(0,1/64,1/32,1/16,1/8,1/4)),
        (8,-1,(1/4,1/8,1/16,1/32,1/64,1/256)),
        (9,1,(1/64,1/32,1/16,1/8,1/4))):
        out.append(np.searchsorted(sign*np.array(thresholds),sign*x[:,field],side="right"))
    return out


def priors(x):
    return [np.ones(len(x),bool),*(x[:,i]<=eps for eps in (2**-46,2**-24) for i in (11,10))]


def grid(data):
    center,s,p,v,turn,x = data
    bins = np.ravel_multi_index(levels(x),SHAPE[1:5])
    result = np.zeros((*SHAPE,8),dtype="i8")
    losses = [(v<k)&(k<=p) for k in (1,2,3)]
    wins = [(p<k)&(k<=v) for k in (1,2,3)]
    events = [np.ones(len(x),bool),*losses,wins[1]&(s%6<2),*wins]
    for i in range(3):
        for j,prior in enumerate(priors(x)):
            valid = ((i==0)|(turn==i))&prior
            for q,mask in enumerate(events):
                h = np.bincount(bins[mask&valid],minlength=7*7*7*6).reshape(SHAPE[1:5])
                for axis in range(4):
                    h = np.flip(np.cumsum(np.flip(h,axis),axis=axis),axis)
                result[i,:,:,:,:,j,q] = h
    return np.vstack([np.zeros((1,8),dtype="i8"),result.reshape(-1,8)])


def development(raw,receipts):
    selection = read(receipts/"selection.json")
    csv = receipts/"development.csv"
    assert selection["development_sha256"]==sha(csv)
    saved = np.loadtxt(csv,delimiter=",",skiprows=1,dtype="i8")
    assert saved.shape==(30871,33) and np.array_equal(saved[:,0],np.arange(30871))
    panels = {}
    for j,p in enumerate(PANELS):
        f = raw/"dev"/(p+".obs")
        assert sha(f)==selection["inputs"][p]
        panels[p] = grid(observations(f))
        assert np.array_equal(panels[p],saved[:,1+j*8:9+j*8])
    a,b = (panels[k][:,4] for k in PANELS[2:])
    assert a[1]>0 and b[1]>0
    worst = np.minimum(a*b[1],b*a[1])
    totals = sum(panels.values())
    safe = (worst>0)&(totals[:,1:4].sum(1)==0)
    # Multiplication by the common denominator preserves the exact ordering.
    picks = {}
    for pool in ("sweep","geometry","calibration"):
        rows = []
        for i,coords in enumerate(np.ndindex(SHAPE),1):
            prior = int(coords[5]!=0)
            active = sum(c>0 for c in coords)
            if pool=="geometry" and prior or pool=="calibration" and (not prior or active!=1):
                continue
            rows.append((-worst[i],-a[i]-b[i],prior,active,totals[i,0],i))
        keep = [r for r in rows if safe[r[-1]]]
        picks[pool] = dict(rule=min(keep)[-1],tested=len(rows),
                           positive=sum(bool(r[0]) for r in rows),qualified=len(keep),
                           qualified_at_90=sum(int(-r[0])*10>=9*int(a[1])*int(b[1]) for r in keep))
        assert picks[pool]==selection[pool]
    assert selection["candidate"]==selection["diagnostic"]==picks["sweep"]["rule"]==2
    return dict(panels=list(panels),matched_counts=int(saved[:,1:].size),**picks)


def verify_pool(base,pool,data):
    n,m = pool["centers"],pool["slots"]
    g = np.fromfile(base.with_suffix(".groups"),dtype="<u2").reshape(n//256,16+m*8)
    assert sha256(g[:,:16].tobytes()).hexdigest()==pool["ordered_groups_sha256"]
    counters = g[:,16:].reshape(n//256,m,8)
    assert (counters[:,:,:4].sum(2)==256).all()
    buf = np.fromfile(base.with_suffix(".bins"),dtype="u1").reshape(-1,5)
    rel = 256*buf[:,1].astype("i4")+buf[:,0]
    group = np.repeat(np.arange(n//256,dtype="i4"),counters[:,:,5].sum(1,dtype="i8"))
    index,slot = group*256+rel//m,rel%m
    assert (rel<256*m).all()
    assert np.array_equal(np.bincount(group*m+slot,minlength=n//256*m),counters[:,:,5].ravel())
    key = index*m+slot
    assert (key[1:]>key[:-1]).all()
    flags = buf[:,2]
    p,v = flags%4,flags//4%4
    old = (buf[:,4]<16)&(flags//32<=6)
    remaining = ~old&(flags//32<=1)&(buf[:,3]%16<=2)&((flags&16)!=0)
    assert old.sum()==pool["incumbent_changes"] and remaining.sum()==pool["opportunities"]
    for field,stored in zip((index,slot,p,v),data[:4],strict=True):
        assert np.array_equal(field[remaining],stored)
    counts = counters.sum(axis=0,dtype="i8")
    for s,before,after in zip(slot[old],p[old],v[old],strict=True):
        counts[s,before] -= 1
        counts[s,after] += 1
        if before<2<=after:
            counts[s,4] -= 1
    counts[:,5] = np.bincount(slot[remaining],minlength=m)
    assert counts.tolist()==pool["counts"]
    assert pool["extra_endpoints"]==counts[:,6].sum() and pool["inherited"]==counts[:,7].sum()
    assert pool["shared_calls"]==256*n*m+pool["extra_endpoints"]
    for ext in ("groups","bins"):
        assert sha(base.with_suffix("."+ext))==pool["streams"][ext]


def verify_counts(table,data,chosen,slots,counts,n):
    index,s,p,v,_,x = data
    inside = np.isin(s,slots)
    keep = chosen&inside
    before,after = p[keep],v[keep]
    gap = x[keep,13]-x[keep,12]
    assert table["cases"]==n*len(slots) and table["changed"]==len(gap)
    assert [table[k] for k in ("better","equal","worse")]==[(gap<0).sum(),(gap==0).sum(),(gap>0).sum()]
    totals = counts[list(slots)].sum(0)
    assert table["eligible"]==inside.sum()==totals[5] and table["curvature_targets"]==totals[4]
    assert table["targets"]==(inside&(p<2)&(v>=2)).sum()
    for k,name in enumerate(LEVELS,1):
        a,b = before>=k,after>=k
        gained,lost = int((b&~a).sum()),int((a&~b).sum())
        sums = Counter(index[keep][b&~a])
        sums.subtract(index[keep][a&~b])
        sq = sum(value**2 for value in sums.values())
        net = gained-lost
        base = int(sum(totals[k:4]))
        row = table[name]
        assert [row[f] for f in ("parent","hits","gained","lost","net","squared_center_sum")]==[
            base,base+net,gained,lost,net,sq]
        mean = net/n/len(slots)
        radius = 2.5758293035489004*math.sqrt((sq-net**2/n)/(n-1)/n)/len(slots)
        assert math.isclose(mean,row["gain"],rel_tol=1e-14)
        assert all(abs(q-z)<1e-14 for q,z in zip(row["ci99"],(mean-radius,mean+radius),strict=True))


def panel(raw,receipts,p,history):
    name = ("dev-" if history else "")+p
    base = raw/("dev" if history else "first")/p
    pool = read(receipts/(name+"-pool.json"))
    report = read(receipts/(name+".json"))
    stress = p.startswith("stress")
    m = 18 if stress else 54
    n = ((524288 if history else 1048576) if stress else (18874368 if history else 20971520))
    for obj in (pool,report):
        assert [obj[k] for k in ("centers","slots","cases","history","panel")]==[n,m,n*m,history,p]
    data = observations(base.with_suffix(".obs"))
    if not history:
        verify_pool(base,pool,data)
    index,s,before,after,turn,x = data
    groups = domains(m)
    counts = np.asarray(pool["counts"],dtype="i8")
    cut = levels(x)
    prior = priors(x)
    masks = {}
    for key,tables in report["by_rule"].items():
        if key=="0":
            mask = np.zeros(len(x),bool)
        else:
            t,*thresholds,j = np.unravel_index(int(key)-1,SHAPE)
            mask = ((t==0)|(t==turn))&prior[j]
            for z,k in zip(cut,thresholds,strict=True):
                mask &= z>=k
        masks[key] = mask
        assert sha256(mask.tobytes()).hexdigest()==report["mask_sha256"][key]
        assert groups.keys()==tables.keys()
        for label,slots in groups.items():
            verify_counts(tables[label],data,mask,slots,counts,n)
    for i,slot in enumerate(report["by_slot"]):
        verify_counts(slot,data,masks["2"],[i],counts,n)
    targets = (s%6<2)&(before<2)&(after>=2)
    a,b = masks["2"],masks["8821"]
    overlap = report["linear_target_overlap"]
    for label,mask in (("both",a&b),("selected_only",a&~b),("geometry_only",~a&b),("neither",~a&~b)):
        assert overlap[label]==(targets&mask).sum()
    for label,mask in (("targets",targets),("strict_losses",(before>=2)&(after<2)),("all",turn>=0)):
        hist = np.bincount(turn[mask],minlength=3)
        assert dict(zip(("tie","flip","same"),hist.tolist()))==report["turns"][label]
    gates = {k+"_preserved":not bool((a&(before>=i)&(after<i)).any()) for i,k in enumerate(LEVELS,1)}
    if not stress:
        count = int(targets.sum())
        gains = report["by_rule"]["2"]["linear"]["strict"]
        gates.update(nonempty=bool(count),recovery=10*int((targets&a).sum())>=9*count,positive=gains["ci99"][0]>0)
    assert gates==report["gates"]
    return dict(policies=len(masks),slots=m,observations=len(index),gates=gates)


def audit(raw,receipts):
    ranking = development(raw,receipts)
    dev = {p:panel(raw,receipts,p,True) for p in PANELS}
    fresh = {p:panel(raw,receipts,p,False) for p in PANELS}
    gates = {"development":True}
    for p,r in fresh.items():
        gates.update({p+"_"+k:v for k,v in r["gates"].items()})
    rule = 2 if all(gates.values()) else 0
    assert read(receipts/"adoption.json")==dict(parent=2007,candidate=2,gates=gates,rule=rule)
    return dict(ranking=ranking,development=dev,fresh=fresh,adopted=rule)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw",type=Path)
    ap.add_argument("receipts",type=Path)
    args = ap.parse_args()
    write_json(args.receipts/"audit.json",audit(args.raw,args.receipts))
