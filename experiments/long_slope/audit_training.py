"""Independently verify both grids by binary searching sorted case measurements."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import write_json
from experiments.long_slope import design, fine, geometry as g, lock, records

SOURCE=Path(__file__).with_name("results")/"training"
GROUPS=tuple((f,p) for f in design.FAMILIES for p in design.PANELS)
COUNTS=("strict_saved","strict_lost","coarse_saved","coarse_lost")


def distributions(panels,direction,edges,signed=False):
    samples=[[] for _ in range(25)]
    for j,a in enumerate(panels):
        s=a["ratio"]
        y=s if signed else np.abs(s)
        allowed=np.ones(len(s),bool)
        if direction=="rise": allowed=s>0
        if direction=="fall": allowed=s<0
        n,v=a["code"]&3,(a["code"]>>2)&3
        for f in range(3):
            domain=allowed&(a["cell"]//2==f)
            for i,k in enumerate((2,1)):
                ix=4*(2*f+j)+i*2
                samples[ix].append(y[domain&(v>=k)&(n<k)])
                samples[ix+1].append(y[domain&(n>=k)&(v<k)])
        samples[-1].append(y[allowed&(((n>=1)&(v<1))|((n>=2)&(v<2)))])
    return np.array([np.searchsorted(np.sort(np.concatenate(parts)),edges,side="right") for parts in samples]).T


def benefit(ct,den):
    return (min(ct[0]*den[1],ct[4]*den[0]),ct[0]+ct[4],ct[2]+ct[6],sum(ct[8::4]),sum(ct[10::4]))


def verify(data,out):
    lock.verify()
    saved=records.read(SOURCE/"selection.json");fine_saved=records.read(SOURCE/"fine-selection.json")
    panels=[records.rows(data/(p+".slopes")) for p in design.PANELS]
    from experiments.affine_finish.common import sha
    assert all(sha(data/(p+".slopes"))==saved["evidence_sha256"][p][".slopes"] for p in design.PANELS)
    den=saved["residuals"]
    tables={d:distributions(panels,d,g.EDGES) for d in g.DIRECTIONS}
    order={"parent":3,"either":0,"rise":1,"fall":2}
    prev=None;seen=set();qualified=cap_count=0;cap=None
    with gzip.open(SOURCE/"scores.csv.gz","rt") as ins:
        reader=csv.reader(ins);header=next(reader)
        assert header[5:]==[f"{f}/{p}/{c}" for f,p in GROUPS for c in COUNTS]
        for d,lo,hi,q,margin,*observed in reader:
            low,high=int(lo),int(hi);observed=list(map(int,observed));key=(d,low,high)
            assert key not in seen;seen.add(key)
            if d=="parent": ct=[0]*24;expanded=0
            else:
                assert 0<=low<high<len(g.EDGES)
                table=tables[d];ct=(table[high,:24]-table[low,:24]).tolist()
                expanded=int(table[min(len(table)-1,high+1),24]-table[max(0,low-1),24])
            eligible=not expanded and not any(ct[1::2])
            assert (ct,int(eligible),expanded)==(observed,int(q),int(margin)), (key,ct,observed,expanded,margin)
            score=(not eligible,*(-v for v in benefit(ct,den)),d!="parent",low!=0,d not in ("parent","either"),low-high,order[d],low,high)
            if prev is None: winner=key
            else: assert prev<=score
            prev=score
            qualified+=int(eligible)
            if low==0 and eligible:
                if cap is None: cap=key
                cap_count+=1
    assert len(seen)==1+3*(len(g.EDGES)-1)*len(g.EDGES)//2
    for name,r in (("cap",cap),("window",winner)):
        assert g.Rule(*r)==lock.RULES[name]
        assert saved["selected"][name]["qualified"]==(cap_count if name=="cap" else qualified)

    edges=[fine.edge(i) for i in range(-1,fine.CELLS+2)]
    cumulative=distributions(panels,"either",edges,signed=True)
    with (SOURCE/"fine-bins.csv").open() as ins:
        reader=csv.reader(ins);next(reader)
        bins=np.array([list(map(int,r[1:])) for r in reader]);assert np.array_equal(bins.cumsum(axis=0),cumulative)
    best=(0,0,0,0,0,1,0,0);best_rule=(0,0);accepted=1
    with (SOURCE/"fine-frontier.csv").open() as ins:
        rows=csv.reader(ins);next(rows)
        for low,row in zip(range(fine.CELLS),rows,strict=True):
            # For this lower edge, every high edge before the first buffered loss qualifies.
            stop=int(np.searchsorted(cumulative[:,-1],cumulative[low,-1],side="right"))-3
            high=min(stop,fine.CELLS);num=max(0,high-low)
            assert list(map(int,row[:2]))==[low,num]
            if not num:
                assert row[2:]==[""]*25
                continue
            ct=(cumulative[high+1,:24]-cumulative[low+1,:24]).tolist()
            assert [int(x) for x in row[2:]]==[high,*ct]
            score=(*benefit(ct,den),0,high-low,-low)
            accepted+=num
            if score>best: best=score;best_rule=(low,high)
    assert lock.RULES["fine"]==fine.FineRule(*best_rule) and accepted==fine_saved["qualified"]
    write_json(out,dict(coarse_candidates=len(seen),coarse_qualified=qualified,qualified_caps=cap_count,
             fine_candidates=1+fine.CELLS*(fine.CELLS+1)//2,fine_qualified=accepted,
             all_ordered_coarse_rows_verified=True,all_fine_bins_and_lower_edge_frontiers_verified=True,selection_sha256=lock.DIGEST))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();verify(args.data,args.output)
