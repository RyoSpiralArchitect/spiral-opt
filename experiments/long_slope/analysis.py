"""Tally every matched center, preserving paired gains, losses and width dependence."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.flank_gate.study import estimate
from experiments.short_flank.analysis import decode as previous_scores
from experiments.long_slope import design, ledger, records

MODES = ledger.MODES
EDGES = tuple((name,"exterior") for name in MODES[1:]) + (("window","cap"),("fine","window"))
PAIR_BITS = 15


def pairs(data,panel):
    manifest=records.read(data/(panel+"-ledger.json"))
    path=data/(panel+".ledger")
    assert sha(path)==manifest["ledger_sha256"] and path.stat().st_size==manifest["groups"]*ledger.STRIDE
    a=np.memmap(path,dtype="u1",mode="r",shape=(manifest["groups"],ledger.STRIDE))
    tables=[Counter() for _ in design.FAMILIES]
    for start in range(0,len(a),2048):
        raw=a[start:start+2048]
        codes=raw[:,:384].astype("u2")
        codes |= np.unpackbits(raw[:,384:432],axis=1,bitorder="little").astype("u2")<<8
        codes |= (raw[:,432:816] != 0).astype("u2")<<9
        for j in range(len(MODES)):
            left=848+48*j
            codes |= np.unpackbits(raw[:,left:left+48],axis=1,bitorder="little").astype("u2")<<(10+j)
        grouped=codes.reshape(-1,6).astype("u4")
        for family in range(3):
            key=grouped[:,2*family] | (grouped[:,2*family+1]<<PAIR_BITS)
            unique,counts=np.unique(key,return_counts=True)
            tables[family].update(dict(zip(unique.tolist(),counts.tolist())))
    return manifest,tables


def statistics(freq,codes,indices,n):
    width=len(indices)
    pair=codes[:,indices]
    prior=previous_scores(pair&1023)
    v=prior[1]
    exterior=np.where(pair&1024,v,prior[-1])
    categories=dict(native=prior[0],v=v,curvature=prior[2],veto=prior[3],short_flank=prior[-1],exterior=exterior)
    for j,mode in enumerate(MODES[1:],1):
        categories[mode]=np.where(pair&(1<<(10+j)),v,exterior)
    def count(mask):
        return int(freq @ mask.sum(axis=1,dtype=np.int64))
    def series(delta,scale=1):
        per=delta.sum(axis=1,dtype=np.int64)
        total=int(freq@per)
        sq=int(freq@(per*per))
        return dict(net=total,squares=sq,nonzero_centers=int(freq@(per!=0)),**estimate(total,sq,n,width*scale))
    result=dict(cases=width*n,choices={name:count((pair & (1<<(10+i))) != 0) for i,name in enumerate(MODES)})
    for level,k in (("strict",2),("coarse",1)):
        hits={name:(values>=k).astype("i2") for name,values in categories.items()}
        c,b,e=hits["curvature"],hits["veto"],hits["exterior"]
        original=c>b;prev=original & (e>0);rem=c>e;veto_wins=b>c
        effects={}
        for name,base in EDGES:
            delta=hits[name]-hits[base]
            effects[name+"_vs_"+base]=dict(saved=count(delta>0),lost=count(delta<0),**series(delta))
        policies={}
        for mode in MODES[1:]:
            hit=hits[mode];d=hit-e
            policies[mode]=dict(additional=count(rem & (hit>0)),still_missed=count(rem & (hit==0)),
                cumulative=count(original & (hit>0)),prior_rescues_retained=count(prev & (hit>0)),
                veto_wins_retained=count(veto_wins & (hit>0)),
                stretch={str(q):series(100*d-q*rem.astype("i2"),100) for q in (50,90,95)})
        result[level]=dict(hits={name:count(h) for name,h in hits.items()},comparisons=effects,
            original_losses=count(original),previous_rescues=count(prev),remaining=count(rem),
            previous_veto_wins=count(veto_wins),policies=policies)
    return result


def gates(groups,mode):
    edge=mode+"_vs_exterior"
    linear=groups["linear_well"]["strict"]; p=linear["policies"][mode]
    criteria=dict(positive_strict_linear=linear["comparisons"][edge]["ci99"][0]>0,
        all_prior_linear_rescues=p["prior_rescues_retained"]==linear["previous_rescues"],
        zero_lost={f:{lev:g[lev]["comparisons"][edge]["lost"]==0 for lev in design.LEVELS} for f,g in groups.items()},
        veto_wins_kept={f:g["strict"]["previous_veto_wins"]==g["strict"]["policies"][mode]["veto_wins_retained"]
                        for f,g in groups.items() if f!="linear_well"})
    passed=criteria["positive_strict_linear"] and criteria["all_prior_linear_rescues"] and all(criteria["veto_wins_kept"].values())
    passed=passed and all(all(v.values()) for v in criteria["zero_lost"].values())
    return dict(passed=passed,criteria=criteria,stretch={**{q:linear["remaining"]>0 and z["ci99"][0]>=0 for q,z in p["stretch"].items()},
                   "full":linear["remaining"]>0 and p["still_missed"]==0})


def analyze(data,panel):
    manifest,tables=pairs(data,panel);n=manifest["centers"]
    groups={}
    for family,table in zip(design.FAMILIES,tables,strict=True):
        keys=np.fromiter(table,dtype="u4")
        codes=np.column_stack((keys&((1<<PAIR_BITS)-1),keys>>PAIR_BITS))
        freq=np.fromiter(table.values(),dtype="i8");assert freq.sum()==n
        record=statistics(freq,codes,[0,1],n)
        record["widths"]={str(w):statistics(freq,codes,[j],n) for j,w in enumerate((.015,.06))}
        groups[family]=record
    assert {mode:sum(g["choices"][mode] for g in groups.values()) for mode in MODES}==manifest["choices"]
    direct={}
    for pair in ("window_vs_cap","fine_vs_window"):
        linear=groups["linear_well"]["strict"]["comparisons"][pair]
        no_losses=all(g[l]["comparisons"][pair]["lost"]==0 for g in groups.values() for l in design.LEVELS)
        direct[pair]=dict(strict_linear_positive=linear["ci99"][0]>0,zero_gross_losses=no_losses,passed=linear["ci99"][0]>0 and no_losses)
    write_json(data/(panel+".json"),dict(panel=panel,centers=n,cases=n*6,budget=256,groups=groups,
              gates={mode:gates(groups,mode) for mode in ("window","cap","fine")},direct=direct,
              ledger_sha256=manifest["ledger_sha256"],selection_sha256=manifest["selection_sha256"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel")
    args=p.parse_args();analyze(args.data,args.panel)
