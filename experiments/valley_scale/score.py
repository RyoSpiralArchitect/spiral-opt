"""Score every paid case, retaining paired gross gains, losses and clustered intervals."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.affine_finish.common import sha, write_json
from experiments.flank_gate.study import estimate
from experiments.valley_scale import anchors, anchor_select, data, design, rules, shoulder, shoulder_select

BLOCKS = {"known+2":(2,.4),"new-3":(-3,.4),"new+1":(1,.4),"new+3":(3,.4),"shoulder+1":(1,.25)}
LEVELS = (("strict",2),("coarse",1))


def ledger(folder, panel, a, cells):
    path = folder/(panel+".ledger")
    stride=2*64*len(cells)+32
    groups,remainder = divmod(path.stat().st_size,stride)
    assert not remainder and groups > 0
    scores = np.memmap(path,mode="r",dtype="u1",shape=(groups,stride))
    hist = np.zeros((len(cells),4096),dtype="i8")
    cursor=0
    h=hashlib.sha256()
    for start in range(0,groups,1024):
        chunk=scores[start:start+1024]
        h.update(chunk[:,-32:].copy().tobytes())
        pair=chunk[:,:-32].reshape(-1,len(cells),2)
        code,flags=pair[:,:,0],pair[:,:,1]
        assert np.all(flags<16) and not np.any(((flags&1)!=0) & ((flags&14)!=0))
        assert not np.any((code&3)==3) and not np.any(((code>>2)&3)==3)
        i,j=np.nonzero(flags&2)
        sparse=a[cursor:cursor+len(i)]
        assert np.array_equal(i+start*64,sparse["center"]) and np.array_equal(j,sparse["slot"])
        assert np.array_equal(code[i,j],sparse["code"]) and np.array_equal(flags[i,j],sparse["flags"])
        cursor+=len(i)
        word=code.astype("u2")|(flags.astype("u2")<<8)
        for j in range(len(cells)):
            hist[j]+=np.bincount(word[:,j],minlength=4096)
    assert cursor==len(a) and np.all(hist.sum(axis=1)==groups*64)
    return hist,groups*64,h.hexdigest()


def previous_lookup(a,cells):
    prev=Path(__file__).resolve().parents[1]/"phase_slope/results/lookup-a.json"
    table=json.loads(prev.read_text())["1"]
    known=np.array([c[0]==2 for c in cells],dtype=bool)[a["slot"]]
    keys=np.ascontiguousarray(a["data"][:,8:12]).view("V32").ravel()
    match=np.zeros(len(a),dtype=bool)
    for key,(low,high,_) in table.items():
        match |= known & (keys==np.void(bytes.fromhex(key))) & (a["data"][:,7]>=float.fromhex(low)) & (a["data"][:,7]<=float.fromhex(high))
    return match


def choices(a,cells):
    result={}
    for name in ("selected",*rules.KINDS):
        rule,cal=rules.locked(name)
        result[name]=data.picks(rule,a,cal)
    result["previous_raw"]=(a["flags"] & 8)!=0
    result["previous_lookup"]=previous_lookup(a,cells)
    return result


def extended_choices(folder,panel,a,base):
    values=anchor_select.extra(folder/(panel+".anchors"),len(a)).T
    wings=shoulder_select.extra(folder/(panel+".wings"),len(a)).T
    out={}
    for mode in ("anchor",*("anchor_"+name for name in anchors.NAMES)):
        rule=anchors.locked(mode)
        out[mode]=np.broadcast_to(anchors.accepts(rule,values),(len(a),))
    wing,integrate=shoulder.locked()
    out["shoulder"]=np.broadcast_to(shoulder.accepts(wing,wings),(len(a),))
    out["integrated"]=base["selected"] | (integrate & out["shoulder"])
    return out


def clustered(ids,delta):
    nz=delta!=0
    if not nz.any():
        return 0
    _,first=np.unique(ids[nz],return_index=True)
    changes=np.add.reduceat(delta[nz].astype("i8"),first)
    return int(changes@changes)


def outcomes(histogram,slots,a,chosen,n):
    use=np.isin(a["slot"],slots)
    sparse=a[use]
    native=sparse["code"]&3; vertex=(sparse["code"]>>2)&3
    weight=histogram[slots].sum(axis=0)
    ids=np.arange(4096); code,flags=ids&255,ids>>8
    nv,v=code&3,(code>>2)&3
    exterior=np.where(flags&1,v,nv)
    curvature=np.where(code&32,v,nv)
    result={"cases":int(weight.sum()),"eligible":len(sparse)}
    assert result["cases"]==n*len(slots)
    options={m:c[use] for m,c in chosen.items()}
    for level,k in LEVELS:
        good=(native<k)&(vertex>=k);bad=(native>=k)&(vertex<k)
        old=int(weight[exterior>=k].sum())
        res={"parent_hits":old,"native_hits":int(weight[nv>=k].sum()),"v_hits":int(weight[v>=k].sum()),
             "curvature_residual":int(weight[(curvature>=k)&(exterior<k)].sum()),
             "actionable":int(good.sum()),"policies":{}}
        for name,take in options.items():
            saved=int((good&take).sum());lost=int((bad&take).sum())
            delta=(good&take).astype("i2")-(bad&take).astype("i2")
            sq=clustered(sparse["center"],delta)
            res["policies"][name]=dict(saved=saved,lost=lost,hits=old+saved-lost,
                additional_V=int(take.sum()),center_squares=sq,**estimate(saved-lost,sq,n,len(slots)))
        result[level]=res
    return result


def score(folder,panel,extended=False):
    cells=design.panel_cells(panel)
    blocks={"deformed+1":(1,.25)} if panel.startswith("challenge-") else BLOCKS
    a=data.rows(folder/(panel+".features"),len(cells))
    histogram,n,group_sha=ledger(folder,panel,a,cells)
    taken=choices(a,cells)
    if extended:
        taken={**taken,**extended_choices(folder,panel,a,taken)}
    results={};checkpoints={}
    for name,(tick,depth) in blocks.items():
        families={}
        for f,family in enumerate(design.FAMILIES):
            slots=[j for j,(p,k,w,d) in enumerate(cells) if (p,k,d)==(tick,f,depth)]
            group=outcomes(histogram,slots,a,taken,n)
            group["widths"]={str(cells[j][2]):outcomes(histogram,[j],a,taken,n) for j in slots}
            families[family]=group
        gates={}
        for mode in taken:
            strict=families["linear_well"]["strict"]
            p=strict["policies"][mode]
            checks=dict(protected=all(v[lev]["policies"][mode]["lost"]==0 for v in families.values() for lev,_ in LEVELS),
                        recovery_at_least_90_percent=strict["actionable"]>0 and 10*p["saved"]>=9*strict["actionable"],
                        strict_linear_positive=p["ci99"][0]>0)
            gates[mode]=dict(passed=all(checks.values()),**checks)
        results[name]=dict(families=families,gates=gates)
        slots=np.isin(a["slot"],[j for j,(p,_,_,d) in enumerate(cells) if (p,d)==(tick,depth)])
        linear=np.isin(a["slot"],[j for j,(p,f,_,d) in enumerate(cells) if (p,f,d)==(tick,0,depth)])
        native=a["code"]&3;vertex=(a["code"]>>2)&3
        checkpoints[name]=[]
        for denom in range(1,5):
            count=n*denom//4
            part=slots&(a["center"]<count)
            pos=linear&(native<2)&(vertex==2)&part
            picks=taken["selected"]
            check=dict(centers=count,actionable=int(pos.sum()),saved=int((pos&picks).sum()),
                       lost_either_threshold=int((part&picks&(native>vertex)).sum()))
            if extended:
                check["generations"]={m:dict(saved=int((pos&taken[m]).sum()),
                    lost_either_threshold=int((part&taken[m]&(native>vertex)).sum())) for m in ("selected","anchor","shoulder","integrated")}
            checkpoints[name].append(check)
    distinct=int(histogram[:,(np.arange(4096)&16)!=0].sum())
    visits=n*len(cells)
    out=dict(panel=panel,centers=n,cases=visits,paid_per_policy=256,shared_physical_calls=visits*256+distinct,
        eligible=len(a),groups=n//64,group_hashes_sha256=group_sha,ledger_sha256=sha(folder/(panel+".ledger")),
        features_sha256=sha(folder/(panel+".features")),checkpoints=checkpoints,blocks=results,
        primary_passed=all(v["gates"]["selected"]["passed"] for k,v in results.items() if k!="known+2"))
    if extended:
        out["generation_gates"]={m:all(v["gates"][m]["passed"] for k,v in results.items() if k!="known+2")
                                 for m in ("selected","anchor","shoulder","integrated")}
    write_json(folder/(panel+("-extended" if extended else "")+".json"),out)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path);parser.add_argument("panel")
    parser.add_argument("--extended",action="store_true")
    opt=parser.parse_args();score(opt.folder,opt.panel,opt.extended)
