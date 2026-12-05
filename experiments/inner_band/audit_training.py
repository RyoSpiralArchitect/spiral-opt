"""Independently verify every candidate using one- and two-dimensional cumulative counts."""
import argparse
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path

import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.inner_band import design,geometry as g,lock
from experiments.inner_band.training import COLUMNS,GROUPS,rows


def audit(data,output):
    lock.verify()
    saved=Path(__file__).with_name("results")/"training"
    chosen=json.loads((saved/"selection.json").read_text())
    partition=[];observations=[]
    for j,panel in enumerate(design.PANELS):
        path=data/(panel+".features")
        h=json.loads((saved/"extraction.json").read_text())[panel]
        assert sha(path)==h["features_sha256"]
        d=rows(path)
        differs=(d["native_gap"]<=.001)!=(d["v_gap"]<=.001)
        differs|=(d["native_gap"]<=.01)!=(d["v_gap"]<=.01)
        observations.append(d[differs]);partition.extend([j]*int(differs.sum()))
    r=np.concatenate(observations);panel=np.asarray(partition)
    metrics=(*r["shape"].T,(r["span"]-6.5)/.5)
    columns=[]
    for i in range(3):
        for j in range(2):
            domain=(r["cell"]//2==i)&(panel==j)
            for tol in (.001,.01):
                p,v=r["native_gap"]<=tol,r["v_gap"]<=tol
                columns.extend((domain&v&~p,domain&p&~v))
    columns.append(np.logical_or.reduce(columns[1::2]))
    flags=np.column_stack(columns).astype(np.int32)
    empty=np.zeros(25,dtype=np.int32);all_counts=flags.sum(axis=0)
    sorted_fields=[]
    for field in metrics:
        order=np.argsort(field,kind="stable")
        sorted_fields.append((field[order],np.vstack((empty,np.cumsum(flags[order],axis=0)))))
    grids={}
    def bounds(w,expanded):
        pad=(w.high-w.low)*.25 if expanded else 0.
        return max(0.,w.low-pad),min(float(g.GRID),w.high+pad)
    def counts(name,rule,expanded):
        if not rule:return empty if name=="parent" else all_counts
        if len(rule)==1:
            w=rule[0];lo,hi=bounds(w,expanded)
            vals,cs=sorted_fields[w.field]
            a=np.searchsorted(vals,lo/g.GRID,side="left")
            b=np.searchsorted(vals,hi/g.GRID,side="right" if hi==g.GRID else "left")
            return cs[b]-cs[a]
        p,q=rule;idx=(p.field,q.field)
        if idx not in grids:
            x,y=metrics[p.field],metrics[q.field];ok=(x>=0)&(y>=0)
            # Both ordinary and buffered pair windows land on the 1/32 grid.
            cell=32*np.minimum(31,(32*x[ok]).astype(int))+np.minimum(31,(32*y[ok]).astype(int))
            grid=np.zeros((33,33,25),dtype=np.int64)
            for j in range(25):
                grid[1:,1:,j]=np.bincount(cell,weights=flags[ok,j],minlength=1024).astype(np.int64).reshape(32,32)
            grids[idx]=grid.cumsum(axis=0).cumsum(axis=1)
        a,b=(int(v/64) for v in bounds(p,expanded));c,d=(int(v/64) for v in bounds(q,expanded))
        grid=grids[idx]
        return grid[b,d]-grid[a,d]-grid[b,c]+grid[a,c]
    denom=chosen["historical_residuals"];result={}
    for kind,exterior in (("inner",False),("exterior",True)):
        ordering=[]
        for name,rule in g.rules(exterior):
            count=counts(name,rule,False).tolist()
            nloss=int(counts(name,rule,True)[-1])
            ct=count[:24]
            qualified=nloss==0 and all(n==0 for n in ct[1::2])
            frac=min(Fraction(ct[j*4],denom[j]) for j in range(2))
            widths=[w.high-w.low for w in rule]
            priority=(not qualified,-frac,-ct[0]-ct[4],-ct[2]-ct[6],-sum(ct[8::4]),-sum(ct[10::4]),
                      len(widths),-min(widths,default=0),-sum(widths),name!="parent",name)
            ordering.append((priority,ct,nloss))
        ordering.sort(key=lambda row:row[0])
        with gzip.open(saved/(kind+"-scores.csv.gz"),"rt") as f:
            for (priority,ct,loss),actual in zip(ordering,csv.DictReader(f),strict=True):
                assert priority[-1]==actual["id"] and (not priority[0])==bool(int(actual["qualified"]))
                assert -priority[1]==Fraction(actual["worst_fraction"]) and loss==int(actual["expanded_loss_cases"])
                assert ct==[int(actual[f"{f}/{p}/{key}"]) for f,p in GROUPS for key in COLUMNS]
        winner=ordering[0][0][-1]
        assert winner==chosen["selected"][kind]["id"] and len(ordering)==chosen["selected"][kind]["rules"]
        result[kind]=dict(rules=len(ordering),qualified=sum(not x[0][0] for x in ordering),first=winner)
    write_json(output,dict(verified=result,disagreements=len(r),both_full_rankings_verified=True,selection_sha256=lock.DIGEST))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("features",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();audit(a.features,a.output)
