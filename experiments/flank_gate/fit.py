"""Exhaustively screen the explanatory flank predicates against the two paid actions."""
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
from experiments.flank_gate import development as dev, solver

COMPONENTS=("strict_familiar","strict_even","strict_odd","strict_cusp_a","strict_cusp_b",
            "coarse_familiar","coarse_even","coarse_odd","coarse_affine_a","coarse_affine_b")


def components(row):
    cohort=row["cohort"]
    if cohort in ("expanded","familiar"):
        idx=0 if cohort=="familiar" else 1+int(row["block"])%2
        return ((idx,int(row["strict"])),(idx+5,int(row["coarse"])))
    idx=int(cohort=="affine-b")
    return ((3+idx,int(row["strict"]) if row["family"]=="cusp" else 0),(8+idx,int(row["coarse"])))


def rank_key(effects,unconditional,size,name):
    f0,fe,fo,sa,sb,c0,ce,co,ca,cb=effects
    margins=(100*sa-99*unconditional[3],100*sb-99*unconditional[4])
    familiar=(2*f0,fe,fo)
    family_short=max(0,-min(familiar))
    cusp_short=max(0,-min(margins))
    coarse_short=max(0,-2*c0,-ce,-co,unconditional[8]-ca-157,unconditional[9]-cb-157)
    return (bool(cusp_short or family_short or coarse_short),cusp_short,family_short,coarse_short,
            -min(familiar),-sum(familiar),-min(margins),-sum(margins),-(2*c0+ce+co),-(ca+cb),size,name)


def read_training(root):
    rows=[]
    hashes={}
    for cohort in dev.COHORTS:
        folder=root/cohort
        meta=json.loads((folder/"summary.json").read_text())
        c.require(meta["cohort"]==cohort and meta["sources"]==c.source_hashes(dev.SOURCES) and
                  all(c.sha(folder/n)==v for n,v in meta["files"].items()),"development data changed")
        hashes[cohort]=c.sha(folder/"summary.json")
        with gzip.open(folder/"differences.csv.gz","rt",newline="") as stream:
            batch=list(csv.DictReader(stream))
        c.require(len(batch)==meta["counts"]["discordant"],"missing differences")
        rows.extend(batch)
    return rows,hashes


def fit(root,out):
    rows,hashes=read_training(root)
    bits=dict.fromkeys(solver.ATOMS,0)
    pos=[0]*len(COMPONENTS); neg=pos.copy()
    for i,row in enumerate(rows):
        bit=1<<i
        for j,s in components(row):
            if s>0: pos[j]|=bit
            if s<0: neg[j]|=bit
        vals={k:float(row[k]) for k in solver.GEOMETRY}
        for name,(key,op,v) in solver.ATOMS.items():
            if vals[key]>=v if op=="ge" else vals[key]<=v:
                bits[name]|=bit

    @lru_cache(maxsize=65536)
    def score(mask):
        return tuple((mask&a).bit_count()-(mask&b).bit_count() for a,b in zip(pos,neg))
    allmask=(1<<len(rows))-1
    uncond=score(allmask)
    out.mkdir(parents=True,exist_ok=False)
    count=eligible=0; top=[]
    with c.compressed(out/"scores.csv.gz") as file:
        writer=csv.writer(file,lineterminator="\n")
        writer.writerow(("rule","tests",*COMPONENTS))
        def visit(name,size,mask):
            nonlocal count,eligible
            effects=score(mask)
            key=rank_key(effects,uncond,size,name)
            count+=1; eligible+=not key[0]
            writer.writerow((name,size,*effects))
            if len(top)<100 or key<top[-1][0]:
                insort(top,(key,effects))
                del top[100:]
        visit("native",0,0)
        visit("always-v",0,allmask)
        for group in solver.secondary():
            secondary="&".join(group)
            base=bits[group[0]]
            if len(group)==2: base&=bits[group[1]]
            visit(secondary,len(group),base)
            for primary in solver.primary_options(group):
                visit(primary+"|"+secondary,1+len(group),base|bits[primary])
    with c.compressed(out/"top.csv.gz") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("rank","rule","tests",*COMPONENTS))
        for i,(key,effects) in enumerate(top,1):
            w.writerow((i,key[-1],key[-2],*effects))
    key,effects=top[0]
    rule=key[-1]
    breakdown={}
    from types import SimpleNamespace
    for row in rows:
        label=row["cohort"]+"/"+row["family"]
        accepted=solver.accepts(solver.parse(rule),SimpleNamespace(**{k:float(row[k]) for k in solver.GEOMETRY}))
        for label in (label,row["cohort"]+"/all"):
            item=breakdown.setdefault(label,{})
            for k,_ in c.LEVELS:
                val=int(row[k])
                if val:
                    col=k+("_v_only_" if val>0 else "_p_only_")+("used_v" if accepted else "used_p")
                    item[col]=item.get(col,0)+1
    selected=dict(winner=rule,clauses=solver.parse(rule),candidates=count,eligible=eligible,tests=key[-2],discordant=len(rows),
                  components=COMPONENTS,selected_effects=effects,unconditional_effects=uncond,breakdown=breakdown,
                  cohort_summaries=hashes,sources=c.source_hashes(dev.SOURCES),
                  scores_sha256=c.sha(out/"scores.csv.gz"),top_sha256=c.sha(out/"top.csv.gz"))
    c.write_json(out/"selection.json",selected)
    print(rule,effects,uncond,eligible,count,c.sha(out/"selection.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("development",type=Path); p.add_argument("output",type=Path)
    a=p.parse_args(); fit(a.development,a.output)
