"""Locate strict straight-V gains outside the locked switch, for diagnosis only."""
import argparse
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import struct
from experiments.affine_finish.common import sha, write_json
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.measured_v.geometry import offer
from experiments.three_valleys.prepare import PARAM
from experiments.outer_v import _levels, layout, ledger, phase_slope, run


def locate(folder,panel):
    """Subtract individual gains from the curvature counts of each 256-center group."""
    import numpy as np
    from experiments.offset_v import data
    from experiments.outer_v import matrix
    n,m = layout.size(panel),54
    base = folder/panel
    groups = data.blocks(base.with_suffix(".groups"),m)
    left = groups["counts"][:,:,4].astype("i4")
    assert len(left)==n//256
    cols = data.decode(groups,base.with_suffix(".bins"))
    rows = np.fromfile(base.with_suffix(".obs"),dtype=ledger.dtype())
    for table,mask in ((cols,data.use(cols,2007)),(rows,matrix.use(rows,2))):
        recovered = mask&(table["parent"]<2)&(table["vertex"]>=2)
        np.add.at(left,(table["center"][recovered]//256,table["slot"][recovered]),-1)
    assert (left>=0).all()
    return [(int(i),int(s),int(left[i,s])) for i,s in zip(*np.nonzero(left),strict=True) if s%6<2]


def describe(paid,decision):
    x,y = paid[254]
    bounds = (-16.,16.)
    def local(points):
        xs = sorted(points)
        j = min(range(len(xs)),key=lambda i:points[xs[i]])
        l,b,r = xs[j-1:j+2]
        left = (points[l]-points[b])/(b-l)
        right = (points[r]-points[b])/(r-b)
        return l,b,r,max(left,right)
    old = dict(paid[:254])
    l,b,r,early = local(old)
    a,c,d,late = local(dict(paid[:255]))
    g = offer(paid[:254],bounds,math.nan)
    if not g:
        reason = "no_offer"
    elif g["probe"]==x:
        reason = "exact"
    elif not l<x<r:
        reason = "outside"
    elif decision["offset"] is None:
        reason = "invalid"
    elif not decision["offset"]["improved"]:
        reason = "no_improvement"
    elif decision["features"] is None:
        reason = "outside_window"
    else:
        reason = "declined"
    close = lambda slope: min(abs(slope*32/t-1.) for t in _levels()["raw"])<=2**-46
    return dict(reason=reason,improved=y<old[b],in_updated_bracket=a<=x<=d,
                prior_low=b,actual=x,updated_low=c,expected=g["probe"] if g else None,
                early=early,late=late,early_level=close(early),late_level=close(late))


def predictions(records):
    n = len(records)
    exact = [r for r in records if r["reason"]=="exact"]
    return dict(nonempty=n>0 and len(exact)>0,mostly_exact=n>0 and 5*len(exact)>=4*n,
                no_improvement=bool(exact) and 3*sum(not q["improved"] for q in exact)>=2*len(exact),
                rare_early=10*sum(q["early_level"] for q in records)<n,
                frequent_late=n>0 and 4*sum(q["late_level"] for q in records)>=n)


def scan(folder,params,panel):
    groups = locate(folder,panel)
    records = []
    digest = sha256(b"spiral-opt/outer-v/remainder/v1\0"+panel.encode())
    extra = 0
    with params.open("rb") as fp:
        for index,s,count in groups:
            start = len(records)
            fp.seek(index*256*PARAM.size)
            t,f,w,r = layout.cells(panel)[s]
            assert f==0
            for i in range(index*256,(index+1)*256):
                raw = fp.read(PARAM.size)
                p = PARAM.unpack(raw)
                fn = layout.objective(p,f,w,r)
                result,_ = measured(run,2,fn,t/8)
                digest.update(raw+struct.pack("<IB",i,s)+bytes.fromhex(result["trace_sha256"]))
                depth = shape(p[0],r)[1]
                gap = result["fun"]+depth
                d = result["decision"]
                paid = result["observations"]
                if gap<=.001 or d["vertex"]==d["final_point"]:
                    continue
                valley = phase_slope.local_ripple.valley(dict(paid[:255]),(-16.,16.),256)
                if not valley or not valley.use_v:
                    continue
                # A separately charged counterfactual. It is never passed to run().
                alternative = fn(d["vertex"])
                digest.update(struct.pack("<IBd",i,s,alternative))
                extra += 1
                if alternative+depth<=.001:
                    records.append(dict(center=i,slot=s,gap=gap,alternative=alternative+depth,**describe(paid,d)))
            assert len(records)-start==count,(index,s,count,len(records)-start)
    n = len(records)
    return dict(panel=panel,params_sha256=sha(params),groups_by_slot=len(groups),cases=len(groups)*256,
                solver_calls=len(groups)*256*256,extra_calls=extra,ordered_sha256=digest.hexdigest(),
                remaining=n,centers=len({q["center"] for q in records}),
                reasons=dict(Counter(q["reason"] for q in records)),
                improved=sum(q["improved"] for q in records),early_level=sum(q["early_level"] for q in records),
                late_level=sum(q["late_level"] for q in records),records=records)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("params",type=Path)
    ap.add_argument("panel",choices=layout.PANELS)
    ap.add_argument("out",type=Path)
    args = ap.parse_args()
    result = scan(args.folder,args.params,args.panel)
    write_json(args.out,result)
    print({k:v for k,v in result.items() if k!="records"})
