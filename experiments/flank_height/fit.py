"""Recompute exterior heights from historical paid prefixes and score the registered grid."""
import argparse
from bisect import insort
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.affine_finish import common as c
from experiments.flank_gate import development as dev, fit as prior
from experiments.flank_height import solver

RESULTS=Path(__file__).with_name("results")
SOURCES=(*dev.SOURCES,"experiments/flank_height/solver.py","experiments/flank_height/fit.py")
GEOMETRY=("edge_height","outer_strength","radius","across","inner","support")


def fit(data,out):
    rows,inputs=prior.read_training(data)
    out.mkdir(parents=True,exist_ok=False)
    fields=("cohort","block","family","width","budget","strict","coarse",*GEOMETRY,"prefix_sha256")
    with c.compressed(out/"features.csv.gz") as stream:
        writer=csv.DictWriter(stream,fields,lineterminator="\n"); writer.writeheader()
        for cohort in dev.COHORTS:
            domain="affine" if cohort.startswith("affine") else "familiar"
            blocks=c.read_json_gz(dev.source(cohort)/"blocks.json.gz")[domain]
            for row in rows:
                if row["cohort"]!=cohort: continue
                width=float(row["width"]); B=int(row["budget"])
                f,bounds,minimum,scale=c.make_case(blocks[int(row["block"])],row["family"],width)
                parent,paid,raw=c.public_parent(f,bounds,B)
                points=dict(paid[:-1]); native=paid[-1][0]
                shape=solver.valley(points,bounds,B)
                need(shape is not None and all(getattr(shape,k)==float(row[k]) for k in dev.solver.GEOMETRY),"flank replay")
                v=solver.finish.coordinates(shape,points,native)[2]; vg=c.gap(min(min(points.values()),f(v)),minimum,scale)
                pg=c.gap(parent["fun"],minimum,scale)
                need(dev.differences(pg,vg)==tuple(int(row[k]) for k in ("coarse","strict")),"replayed outcomes")
                row["edge_height"]=shape.edge_height
                row["prefix_sha256"]=solver.finish.sha(raw[:-16])
                writer.writerow({k:row[k] for k in fields})
    masks={k:0 for k in solver.ATOMS}; pos=[0]*10; neg=[0]*10
    for i,r in enumerate(rows):
        bit=1<<i
        for j,x in prior.components(r):
            if x>0: pos[j]|=bit
            elif x<0: neg[j]|=bit
        for a,(f,op,t) in solver.ATOMS.items():
            x=float(r[f])
            if (x>=t if op=="ge" else x<=t): masks[a]|=bit
    @lru_cache(maxsize=65536)
    def score(mask): return tuple((mask&a).bit_count()-(mask&b).bit_count() for a,b in zip(pos,neg))
    allmask=(1<<len(rows))-1; uncond=score(allmask)
    top=[]; count=eligible=0
    with c.compressed(out/"scores.csv.gz") as stream:
        writer=csv.writer(stream,lineterminator="\n"); writer.writerow(("rule","tests",*prior.COMPONENTS))
        for name,groups in solver.rule_groups():
            mask=0
            for group in groups:
                selected=allmask
                for a in group: selected&=masks[a]
                mask|=selected
            tests=sum(map(len,groups)); values=score(mask); key=prior.rank_key(values,uncond,tests,name)
            writer.writerow((name,tests,*values)); eligible+=not key[0]; count+=1
            if len(top)<100 or key<top[-1][0]:
                insort(top,(key,values)); del top[100:]
    with c.compressed(out/"top.csv.gz") as f:
        w=csv.writer(f,lineterminator="\n"); w.writerow(("rank","rule","tests",*prior.COMPONENTS))
        for i,(key,values) in enumerate(top,1):w.writerow((i,key[-1],key[-2],*values))
    k,vals=top[0]; policy=k[-1]; groups=solver.parse(policy)
    breakdown={}
    for r in rows:
        accept=any(all(float(r[key])>=t if op=="ge" else float(r[key])<=t for key,op,t in group) for group in groups)
        for tag in (r["family"],"all"):
            acc=breakdown.setdefault(r["cohort"]+"/"+tag,{})
            for level in ("coarse","strict"):
                v=int(r[level])
                if v:
                    col=f"{level}_{'v' if v>0 else 'p'}_only_used_{'v' if accept else 'p'}"
                    acc[col]=acc.get(col,0)+1
    meta=dict(winner=policy,clauses=groups,tests=k[-2],candidates=count,eligible=eligible,discordant=len(rows),components=prior.COMPONENTS,
              selected_effects=vals,unconditional_effects=uncond,breakdown=breakdown,cohort_summaries=inputs,sources=c.source_hashes(SOURCES),
              files={n:c.sha(out/n) for n in ("features.csv.gz","scores.csv.gz","top.csv.gz")})
    c.write_json(out/"selection.json",meta)
    print(policy,vals,eligible,count,c.sha(out/"selection.json"),flush=True)


need=c.require
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("development",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();fit(a.development,a.output)
