"""Independently unpack ledgers and check the locked policies by explicit hit transitions."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json

HERE = Path(__file__).parent
LEVELS = ("coarse","strict","ultra")
Z = 2.5758293035489004


def domains(slots):
    groups = {"all":list(range(slots))}
    for i,k in enumerate(("linear","quadratic","ripple_decoy")):
        groups[k] = [s for s in range(slots) if s%6//2==i]
    if slots==54:
        groups["nominal_primary"] = [6,7,12,13,18,19]
        starts = dict(nominal=12,amplitude=24,depth=30,independent=36,ratio_preserved=42,quartic=48)
    else:
        starts = dict(nominal=0,depth=6,independent=12)
    return groups|{k:[s,s+1] for k,s in starts.items()}


def load(base,n,m,additional):
    h = sha256()
    g = np.fromfile(base.with_suffix(".groups"),dtype="<u2").reshape(n//256,16+m*8)
    h.update(g[:,:16].tobytes())
    counters = g[:,16:].reshape(n//256,m,8)
    assert (counters[:,:,:4].sum(axis=2)==256).all()
    if additional:
        a = np.fromfile(base.with_suffix(".rows"),dtype="<u4,u1,u1,u1,u1,7<f8")
        centers,slots,pc,vc = [a["f"+str(i)] for i in range(4)]
        x = a["f5"]
        for gap,grade in ((x[:,5],pc),(x[:,6],vc)):
            assert np.array_equal((gap[:,None]<=[.01,.001,1e-8]).sum(axis=1),grade)
        def calibrated(filename):
            modes = json.loads((HERE/"results"/filename).read_text())["modes"]["scaled"]
            out = np.zeros(len(x),dtype=bool)
            for level in modes:
                out |= abs(x[:,4]/level-1)<=2.**-46
            return out&(x[:,0]<=.5)
        old = calibrated("calibration.json")
        new = calibrated("recalibration.json")
        masks = dict(parent=np.full(len(x),False),open=np.full(len(x),True),frozen=old,
                     additional=new,union=old|new)
    else:
        buf = np.fromfile(base.with_suffix(".bins"),dtype="u1").reshape(-1,5)
        rel = 256*buf[:,1].astype("i4")+buf[:,0]
        offset = np.repeat(np.arange(n//256,dtype="i4")*256,counters[:,:,5].sum(1,dtype="i8"))
        centers,slots = offset+rel//m,rel%m
        pc,vc = buf[:,2]%4,(buf[:,2]//4)%4
        improved = (buf[:,2]//16)%2>0
        distance = buf[:,2]//32
        calibrated = buf[:,4]<16
        selected = calibrated&(distance<=6)
        masks = {"0":np.full(len(buf),False),"72":np.full(len(buf),True),
                 "54":distance<=5,"63":distance<=6,"2007":selected,"2016":calibrated,
                 "2079":selected&improved,"2151":selected&~improved}
    positions = centers*m+slots
    assert (positions[1:]>positions[:-1]).all() and (centers<n).all()
    assert np.array_equal(np.bincount((centers//256)*m+slots,minlength=n//256*m),counters[:,:,5].ravel())
    return centers,slots,pc,vc,masks,counters.sum(0,dtype="i8"),h.hexdigest()


def check_hit(report,counts,k,pc,vc,idx,n,width):
    g = (pc<k)&(vc>=k)
    l = (pc>=k)&(vc<k)
    different = g|l
    if different.any():
        deltas = np.bincount(idx[different],weights=np.where(l[different],-1.,1.))
        sq = int(np.dot(deltas,deltas))
    else:
        sq = 0
    gained,lost = int(g.sum()),int(l.sum())
    net = gained-lost
    base = int(sum(counts[k:4]))
    assert [report[j] for j in ("parent","hits","gained","lost","net","squared_center_sum")]==[
        base,base+net,gained,lost,net,sq]
    rate = net/n/width
    w = Z*math.sqrt((sq-net**2/n)/(n-1)/n)/width
    assert math.isclose(rate,report["gain"],rel_tol=1e-14)
    assert all(abs(a-b)<1e-14 for a,b in zip(report["ci99"],[rate-w,rate+w],strict=True))


def audit(folder,panel,report):
    extra = panel.startswith("stress-transfer")
    n = 2_097_152 if extra else 524_288 if panel.startswith("stress") else 18_874_368
    m = 18 if panel.startswith("stress") else 54
    base = folder/panel
    assert [report[k] for k in ("panel","centers","slots","cases")]==[panel,n,m,n*m]
    for k in (("groups","rows") if extra else ("groups","bins","picked")):
        assert report["streams"][k]==sha(base.with_suffix("."+k))
    centers,slots,parent,vertex,masks,totals,digest = load(base,n,m,extra)
    assert report["ordered_groups_sha256"]==digest
    assert report["extra_calls"]==totals[:,6].sum()
    assert report["shared_evaluations"]==256*n*m+report["extra_calls"]
    assert set(report["by_rule"])==set(masks)
    selected = "union" if extra else "2007"
    count = 0
    for name,use in masks.items():
        subset = report["by_rule"][name]
        entries = [(s,subset[k]) for k,s in domains(m).items()]
        if name==selected:
            entries += [([i],report["by_slot"][i]) for i in range(m)]
        p,v,i,s = parent[use],vertex[use],centers[use],slots[use]
        for keys,r in entries:
            lut = np.zeros(m,dtype=bool)
            lut[keys] = True
            mask = lut[s]
            counts = totals[keys].sum(0)
            assert [r[k] for k in ("cases","targets","eligible","changed","inherited")]==[
                n*len(keys),counts[4],counts[5],mask.sum(),counts[7]]
            pc,vc,ids = p[mask],v[mask],i[mask]
            for k,level in enumerate(LEVELS,1):
                check_hit(r[level],counts,k,pc,vc,ids,n,len(keys))
                count += 1
    headline = report["by_rule"][selected]["all"]
    ok = not (headline["coarse"]["lost"] or headline["strict"]["lost"])
    if extra or m==54:
        for key in ("depth","independent"):
            ok &= report["by_rule"][selected][key]["strict"]["ci99"][0]>0
            for j in domains(m)[key]:
                r = report["by_slot"][j]
                ok &= r["targets"]>0 and r["strict"]["gained"]*10>=r["targets"]*9
    assert ok==all(report["checks"].values())
    return dict(panel=panel,centers=n,slots=m,eligible=len(slots),distinct_policies=len(masks),
                checked_hit_records=count,changed=int(masks[selected].sum()),panel_passed=ok,
                ordered_groups_sha256=digest)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("panel")
    p.add_argument("out",type=Path)
    a = p.parse_args()
    source = a.out/(a.panel+".json")
    result = audit(a.folder,a.panel,json.loads(source.read_text()))
    write_json(a.out/(a.panel+"-audit.json"),result)
    print(result,flush=True)
