"""Rescore the complete grid from the archived features using first-crossing array predicates."""
import argparse
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.short_flank import design,geometry as g,lock,training


def describe_short_span_bands(rows):
    """Post-selection historical diagnostic at two exactly flat short intervals."""
    span,slope=rows["runs"][:,1,:2].T
    native=rows["code"]&3
    v=rows["code"]>>2&3
    admits=(rows["short_span"]<6.5)&(slope==0.)
    bands={}
    for low,high in ((6.5,7.),(7.,8.),(8.,10.),(10.,float("inf"))):
        inside=admits&(span>=low)&(span<high)
        counts={}
        for i,f in enumerate(design.FAMILIES):
            for panel,p in enumerate(("a","b")):
                selected=inside&(rows["cell"]//2==i)&(rows["panel"]==panel)
                def hits(mask):
                    return int(np.count_nonzero(selected&mask))
                counts[f"{f}/{p}"]=dict(disagreements=int(selected.sum()),
                    strict_saved=hits((native<2)&(v==2)),strict_lost=hits((v<2)&(native==2)),
                    coarse_saved=hits((native<1)&(v>=1)),coarse_lost=hits((v<1)&(native>=1)))
        bands[f"[{low:g},{high:g})"]=counts
    return bands


def audit(path,out):
    root=Path(__file__).with_name("results")/"training";lock.verify()
    old=json.loads((root/"selection.json").read_text())
    assert sha(path)==old["features_sha256"]
    all_rows=np.memmap(path,mode="r",dtype=training.DTYPE)
    rows=all_rows[all_rows["status"]==4]
    run=np.array(rows["runs"]);short=rows["short_span"];long=rows["long_span"];ix=np.arange(len(rows))
    with gzip.open(root/"scores.csv.gz","rt") as f: archive=list(csv.DictReader(f))
    lookup={r["id"]:r for r in archive};cache={};ordering=[];pos=[];diagnostic={}
    qualified_by_depth={0:0,**dict.fromkeys(g.DEPTHS,0)}
    positive_in_one_panel=0
    group=(rows["cell"]//2*2+rows["panel"]).astype(np.int32)
    native=rows["code"]&3;v=(rows["code"]>>2)&3
    bins=[np.where((native>=lev)==(v>=lev),12,2*group+(native>=lev)) for lev in (2,1)]
    chosen=np.zeros(len(rows),dtype=bool)
    def effects(tally):
        return {f"{f}/{p}":dict(zip(training.KEYS,ct,strict=True)) for (f,p),ct in zip(training.GROUPS,tally,strict=True)}
    def score(rule,mask):
        nonlocal chosen,positive_in_one_panel
        name=rule.id if rule else "keep-plateau";saved=lookup[name]
        sig=np.packbits(mask).tobytes()
        if sig not in cache:
            a,b=[np.bincount(labels[mask],minlength=13)[:12].reshape(6,2) for labels in bins]
            cache[sig]=np.column_stack((a,b)).tolist()
        ct=cache[sig]
        allowed=all(not t[1] and not t[3] for t in ct)
        gains=[ct[0][0],ct[1][0]]
        qualified_by_depth[rule.depth if rule else 0]+=int(allowed)
        positive_in_one_panel+=int(min(gains)==0<max(gains))
        frac=min(Fraction(gains[0],11275),Fraction(gains[1],11457))
        for (f,p),entry in zip(training.GROUPS,ct,strict=True):
            assert [int(saved[f"{f}/{p}/{k}"]) for k in training.KEYS]==entry
        assert int(saved["qualified"])==allowed and Fraction(saved["worst_remaining_fraction"])==frac
        tie=(rule.depth,g.MODES.index(rule.mode),g.GUARDS.index((rule.guard,rule.drift)),rule.tolerance,
             int(rule.units=="long"),-rule.reach) if rule else (0,0,0,0.,0,0.)
        ordering.append((not allowed,-frac,-sum(gains),-sum(t[2] for t in ct[:2]),-sum(t[0] for t in ct[2:]),
                         -sum(t[2] for t in ct[2:]),*tie,name))
        if name==lock.RULE_ID: chosen=mask.copy()
        if min(gains)>0: pos.append((name,ct))
        if rule and rule.mode=="exact" and rule.units=="half" and rule.tolerance==0. and rule.guard=="none" and (
                rule.depth==2 or rule.reach==10.):
            diagnostic[name]=effects(ct)
    score(None,np.zeros(len(rows),dtype=bool))
    for units,reach in g.REACHES:
        target=np.full(len(rows),reach) if units=="half" else reach*long
        # Geometric lengths increase and all three excursion measures are cumulative maxima.
        # Evaluate an up-to policy once at the first crossing, independently of the bitset fitter.
        crosses=run[:,1:,0]>=target[:,None]
        first=1+np.argmax(crosses,axis=1)
        possible=(short<target)&crosses.any(axis=1)
        crossing=run[ix,first,:]
        for depth in g.DEPTHS:
            for mode in g.MODES:
                if mode=="exact":
                    values=run[:,depth-1,:];eligible=(short<target)&(values[:,0]>=target)
                else:
                    values=crossing;eligible=possible&(first+1<=depth)
                for tol in g.SLOPES:
                    flat=eligible&(values[:,1]>=0)&(values[:,1]<=tol)
                    for kind,limit in g.GUARDS:
                        mask=flat if kind=="none" else flat&(values[:,2 if kind=="own" else 3]<=limit)
                        score(g.Rule(depth,mode,units,reach,tol,kind,limit),mask)
    ordering.sort()
    assert [r[-1] for r in ordering]==[r["id"] for r in archive] and ordering[0][-1]==lock.RULE_ID
    active=np.flatnonzero(all_rows["status"]==4);all_chosen=np.zeros(len(all_rows),dtype=bool);all_chosen[active]=chosen
    code=all_rows["code"];res=(all_rows["cell"]<2)&((code&3)<2)&((code>>2&3)==2)
    with gzip.open(root/"historical-residuals.csv.gz","rt") as f:
        for idx,item in zip(np.flatnonzero(res),csv.DictReader(f),strict=True):
            r=all_rows[idx]
            assert (training.extract.NAMES[r["panel"]],int(r["center"]),int(r["cell"]),bytes(r["prefix"]).hex(),
                    g.STATUS[r["status"]],int(r["long_side"]),float(r["long_span"]),float(r["short_span"]),lock.RULE.depth*bool(all_chosen[idx]))==(
                  item["panel"],int(item["center"]),int(item["cell"]),item["paid_prefix_sha256"],item["anchor"],int(item["long_side"]),
                  float(item["long_span"]),float(item["short_span"]),int(item["accepted_intervals"]))
    ranges={}
    for j,p in enumerate(training.extract.NAMES):
        m=(rows["panel"]==j)&(rows["cell"]<2)&(v==2)&(native<2)
        counts={s:int(np.count_nonzero(res&(all_rows["panel"]==j)&(all_rows["status"]==i))) for i,s in enumerate(g.STATUS)}
        assert counts==old["anchor_counts"][p]
        def interval(a):return [float(a[m].min()),float(a[m].max())]
        ranges[p]=dict(eligible=int(m.sum()),initial_short=interval(short),fixed_long=interval(long),short_after_one_extra_point=interval(run[:,1,0]),
                       exactly_flat_after_one_extra=int(np.count_nonzero(m&(run[:,1,1]==0))))
    def cheapest(item):
        _,ct=item;strict=sum(x[1] for x in ct[2:]);coarse=sum(x[3] for x in ct[2:])
        return strict,coarse,-sum(x[0] for x in ct[:2]),item[0]
    best=min(pos,key=cheapest) if pos else None
    ceilings=[old["anchor_counts"][p]["eligible"] for p in training.extract.NAMES]
    full=[(nm,c) for nm,c in pos if [c[0][0],c[1][0]]==ceilings]
    def describe(item):return dict(id=item[0],effects=effects(item[1])) if item else None
    result=dict(rules=len(ordering),all_ranks_verified=True,qualified=sum(not a[0] for a in ordering),
                selected=ordering[0][-1],unique_eligible_masks=len(cache),residual_ids_verified=int(np.count_nonzero(res)),
                rules_with_positive_strict_linear_gain_in_both=len(pos),rules_reaching_observable_ceiling_in_both=len(full),
                minimum_total_strict_control_losses_with_any_linear_gain={f:min(sum(r[1] for r in c[i:i+2]) for _,c in pos)
                   for f,i in (("quadratic_well",2),("ripple_decoy",4))} if pos else {},
                strict_only_loss_free_with_any_linear_gain=sum(all(r[1]==0 for r in c) for _,c in pos),
                least_strict_control_losses_with_any_linear_gain=describe(best),
                least_strict_control_losses_at_observable_ceiling=describe(min(full,key=cheapest) if full else None),
                qualified_by_maximum_intervals=qualified_by_depth,positive_strict_linear_in_only_one_panel=positive_in_one_panel,
                linear_eligible_geometry=ranges,simple_exact_depth_or_reach_sweep=diagnostic,
                descriptive_historical_two_interval_bands=describe_short_span_bands(rows))
    write_json(out,result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("features",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();audit(a.features,a.output)
