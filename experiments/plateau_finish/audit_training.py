"""Recompute every candidate with NumPy masks and audit every prior residual ID."""
import argparse
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.plateau_finish import design,geometry as g,lock,training


def audit(raw,out):
    folder=Path(__file__).with_name("results")/"training"
    selection=json.loads((folder/"selection.json").read_text())
    lock.verify()
    assert sha(raw)==selection["features_sha256"]
    rows=np.memmap(raw,mode="r",dtype=training.DTYPE)
    vals=rows["values"]
    code=rows["code"]
    p,v=code%4,code//4%4
    assert np.all((code//16)==7) and np.all(p!=v)
    label=(2*(rows["cell"]//2)+rows["panel"]).astype(np.int32)
    buckets=[]
    for threshold in (2,1):
        buckets.append(np.where((p>=threshold)==(v>=threshold),12,2*label+(p>=threshold)))
    with gzip.open(folder/"scores.csv.gz","rt") as f:
        scored=list(csv.DictReader(f))
    lookup={r["id"]:r for r in scored}
    cache={}
    keys=[]
    chosen_mask=None
    frontier={}
    exact_extent={}
    def check(rule,mask):
        nonlocal chosen_mask
        packed=np.packbits(mask).tobytes()
        if packed not in cache:
            a,b=(np.bincount(x[mask],minlength=13)[:12].reshape(6,2) for x in buckets)
            cache[packed]=np.column_stack((a,b)).tolist()
        counts=cache[packed]
        name=rule.id if rule else "keep-bilateral"
        expected=lookup[name]
        allowed=all(max(x[1],x[3])==0 for x in counts)
        strict=[r[0] for r in counts[:2]]
        frac=min(Fraction(strict[0],9087),Fraction(strict[1],9281))
        assert int(expected["qualified"])==int(allowed) and Fraction(expected["worst_residual_fraction"])==frac
        for (fam,panel),group in zip(training.GROUPS,counts,strict=True):
            for k,x in zip(training.KEYS,group,strict=True): assert int(expected[f"{fam}/{panel}/{k}"])==x
        tie=((rule.start+rule.length,[a[0] for a in g.MODELS].index(rule.model),g.SUPPORT.index(rule.support),
              rule.tolerance,-rule.extent) if rule else (0,0,0,0,0))
        key=(not allowed,-frac,-sum(strict),-sum(t[2] for t in counts[:2]),-sum(t[0] for t in counts[2:]),*tie,name)
        keys.append(key)
        if name==lock.RULE_ID: chosen_mask=mask.copy()
        if rule and allowed and (rule.length not in frontier or key<frontier[rule.length][0]):
            frontier[rule.length]=(key,name,strict)
        if rule and rule.start==2 and rule.length==1 and rule.support=="both" and rule.model=="flat" and rule.tolerance==0.:
            exact_extent[str(rule.extent)]={f"{f}/{panel}":dict(zip(training.KEYS,x,strict=True))
                                           for (f,panel),x in zip(training.GROUPS,counts,strict=True)}
    check(None,np.zeros(len(rows),dtype=bool))
    models={}
    for mod,scope,limit,adv in g.MODELS:
        m=vals[:,:,0]>0
        if scope is not None:
            ev,eq=vals[:,:,1+scope*2],vals[:,:,2+scope*2]
            m=m&(ev>=0)&(ev<=limit)
            if adv: m=m&(eq-ev>=adv)
        models[mod]=m
    for pos,length in enumerate(g.LENGTHS):
        flat=vals[:,:,5+pos];span=vals[:,:,11+pos]
        for tol in g.TOLERANCES:
            flat_ok=(flat>=0)&(flat<=tol)
            for extent in g.EXTENTS:
                run=flat_ok&(span>=extent)
                for mod,model in models.items():
                    ok=run&model
                    a=np.zeros(len(rows),dtype=bool);b=a.copy()
                    for j,start in enumerate(g.STARTS):
                        a|=ok[:,j];b|=ok[:,3+j]
                        for support,mask in (("toward",a),("away",b),("either",a|b),("both",a&b)):
                            check(g.Rule(start,length,tol,extent,support,mod),mask)
    keys.sort()
    assert [k[-1] for k in keys]==[r["id"] for r in scored] and keys[0][-1]==lock.RULE_ID
    checks={}
    span_limits={}
    for panel in range(2):
        ids=(rows["panel"]==panel)&(rows["cell"]<2)&(v==2)&(p<2)
        left,right=vals[:,0],vals[:,3]
        valid=(left[:,5]>=0)&(right[:,5]>=0)
        flat=valid&(left[:,5]==0)&(right[:,5]==0)
        long=(left[:,11]>=4)&(right[:,11]>=4)
        conditions=(~valid,valid&~flat,flat&~long,flat&long)
        checks[training.extract.PANEL_NAMES[panel]]=dict(zip(("unavailable","nonflat","both_flat_short","rescued"),
                 (int(np.count_nonzero(ids&cond)) for cond in conditions),strict=True))
        assert np.array_equal(chosen_mask[ids],(flat&long)[ids])
        span=np.minimum(left[:,11],right[:,11])
        harmed=(rows["panel"]==panel)&flat&(p>v)
        selected_linear=ids&flat&long
        short_linear=ids&flat&~long
        span_limits[training.extract.PANEL_NAMES[panel]]=dict(
            largest_span_losing_any_incumbent_hit=float(span[harmed].max()),
            largest_flat_span_among_unrescued_linear=float(span[short_linear].max()),
            smallest_span_among_rescued_linear=float(span[selected_linear].min()),
            largest_span_among_rescued_linear=float(span[selected_linear].max()))
    with gzip.open(folder/"historical-residuals.csv.gz","rt") as f:
        exact=csv.DictReader(f)
        ids=np.flatnonzero((rows["cell"]<2)&(v==2)&(p<2))
        assert len(ids)==18368
        for item,j in zip(exact,ids,strict=True):
            row=rows[j];panel=training.extract.PANEL_NAMES[row["panel"]]
            assert (panel,int(row["center"]),int(row["cell"]),bool(chosen_mask[j]),bytes(row["prefix"]).hex())==(
                item["panel"],int(item["center"]),int(item["cell"]),bool(int(item["rescued"])),item["paid_prefix_sha256"])
    write_json(out,dict(candidates=len(keys),qualified=sum(not k[0] for k in keys),distinct_historical_decision_masks=len(cache),
               selected=keys[0][-1],full_recovery_qualifiers=sum(not k[0] and k[1]==-1 for k in keys),
               all_strict_residual_ids_verified=len(ids),linear_residual_reasons=checks,
               historical_span_limits_with_other_predicates_fixed=span_limits,
               best_qualified_by_run_length={str(n):dict(rule=name,strict_gains=h) for n,(_,name,h) in sorted(frontier.items())},
               two_flat_flanks_extent_sweep=exact_extent))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("features",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();audit(args.features,args.output)
