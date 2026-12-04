"""Fit one admission and one veto to past matched T2/T4 outcomes."""
import argparse
import csv
import gzip
import json
from functools import lru_cache
from math import lcm
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.gate_correction import solver
from experiments.gate_sweep import study as prior
from experiments.gate_sweep.followup import fit as oldfit
from experiments.gate_sweep.followup import study as geometry


HISTORY=ROOT/"experiments/gate_sweep/results"
GROUPS=(("initial","familiar"),("initial","affine"),("geometry","familiar"),("geometry","affine"))
SIZES=(589824,327680,1048576,524288)
POOLED=(SIZES[0]+SIZES[2],SIZES[1]+SIZES[3])
WEIGHT=lcm(*SIZES,*POOLED)
SOURCES=tuple(dict.fromkeys((*geometry.SOURCES,"experiments/gate_sweep/followup/__init__.py",
                            "experiments/gate_correction/solver.py","experiments/gate_correction/fit.py")))
FIELDS=("archive","stage","domain","block","family","width","budget","prior","coarse","strict",*solver.FEATURE_NAMES)
sha=oldfit.sha


@lru_cache(maxsize=5)
def blocks(archive,stage):
    path=(HISTORY if archive=="initial" else HISTORY/"followup")/stage/"blocks.json.gz"
    with gzip.open(path,"rt") as f:
        return json.load(f)


def replay(row,archive):
    stage,domain=row["stage"], row["domain"]
    b=int(row["block"])
    cell=row["family"],float(row["width"]),int(row["budget"])
    block=blocks(archive,stage)[domain][b]
    f,bounds,minimum,scale=prior.common.cases.make_case(block,*cell[:2])
    prefix=None
    gaps=[]
    for fixed in (prior.T2,prior.T4):
        paid=[]
        def observed(x):
            y=f(x)
            paid.append((x,y))
            return y
        result=prior.terminal.solver.run_rule(fixed,observed,bounds,cell[2])
        if len(paid)!=cell[2] or (prefix is not None and paid[:-4]!=prefix):
            raise ValueError("historical prefix or cost mismatch")
        prefix=paid[:-4]
        gaps.append(prior.common.gap(result["fun"],minimum,scale))
    delta=[(gaps[1]<=q)-(gaps[0]<=q) for q in (.01,.001)]
    if delta!=[int(row["coarse"]),int(row["strict"])]:
        raise ValueError("historical outcome differs from the published data")
    feat=solver.features(prefix,bounds)
    expected=json.loads(row["features"]) if archive=="initial" else {k:float(row[k]) for k in solver.original.FEATURE_NAMES}
    if any(feat[k]!=v for k,v in expected.items()):
        raise ValueError("different historical observations")
    old=solver.previous.choose_cutoff(solver.PREVIOUS,feat)
    if archive=="geometry" and old!=int(row["cutoff"]):
        raise ValueError("wrong historical geometry decision")
    return dict(archive=archive,stage=stage,domain=domain,block=b,family=cell[0],width=cell[1],budget=cell[2],
                prior=old,coarse=delta[0],strict=delta[1],**feat)


def extract(source,target):
    initial=HISTORY/"followup/development/differences.csv.gz"
    manifest=json.loads((initial.parent/"selection.json").read_text())
    if sha(initial)!=manifest["differences_sha256"]:
        raise ValueError("wrong initial discordance table")
    with prior.common.compressed(target) as f:
        writer=csv.DictWriter(f,FIELDS,lineterminator="\n")
        writer.writeheader()
        with gzip.open(initial,"rt",newline="") as source_table:
            for row in csv.DictReader(source_table):
                writer.writerow(replay(row,"initial"))
        for stage,domain,n in [("confirm","familiar",SIZES[2]),("transfer","affine",SIZES[3])]:
            cases=source/stage/"cases.csv.gz"
            meta=json.loads((HISTORY/"followup"/stage/"summary.json").read_text())
            if sha(cases)!=meta["raw_sha256"]:
                raise ValueError(f"unexpected {stage} raw file")
            count=0
            with gzip.open(cases,"rt",newline="") as source_table:
                for row in csv.DictReader(source_table):
                    count+=1
                    t2,t4=float(row["t2_gap"]),float(row["t4_gap"])
                    coarse,strict=[(t4<=q)-(t2<=q) for q in (.01,.001)]
                    if coarse or strict:
                        row.update(stage=stage,domain=domain,coarse=coarse,strict=strict)
                        writer.writerow(replay(row,"geometry"))
            if count!=n:
                raise ValueError("missing development cases")


def length(name):
    return 0 if name=="off" else 1+name.count("+")


def frontier(side,masks,target):
    """Remove a correction only when another weakly improves every ranking component."""
    factor=1 if side=="admit" else -1
    unique={}
    for name,mask in masks.items():
        def delta(index):
            pos,neg=target[index]
            return factor*((mask & pos).bit_count()-(mask & neg).bit_count())
        vector=tuple(delta(j) for j in range(6))
        best=unique.get(vector)
        if best is None or (length(name),name)<(length(best),best):
            unique[vector]=name
    retained=[]
    for v,name in sorted(unique.items(),key=lambda kv:-sum(kv[0])):
        if not any(all(a>=b for a,b in zip(u,v)) for u,_ in retained):
            retained.append((v,name))
    return retained,len(unique)


def rank(rows):
    atoms=dict.fromkeys(solver.ATOMS,0)
    side_bits={2:0,4:0}
    all_bits=(1<<len(rows))-1
    targets=[[0,0] for _ in range(6)]  # four archive/domain strict gains, two pooled coarse gains
    old_vs_t4_affine=0
    for i,r in enumerate(rows):
        bit=1<<i
        features={k:float(r[k]) for k in solver.FEATURE_NAMES}
        old=int(r["prior"])
        if solver.previous.choose_cutoff(solver.PREVIOUS,features)!=old:
            raise ValueError("invalid reference decision")
        side_bits[old]|=bit
        group=GROUPS.index((r["archive"],r["domain"]))
        strict,coarse=int(r["strict"]),int(r["coarse"])
        for j,sign in ((group,strict),(4+group%2,coarse)):
            if sign:
                targets[j][int(sign<0)]|=bit
        if group%2==1 and old==2:
            old_vs_t4_affine-=strict
        for name,(key,op,v) in solver.ATOMS.items():
            if (features[key]>=v if op=="ge" else features[key]<=v):
                atoms[name]|=bit
    masks={}
    for name,_ in solver.regions():
        if name=="off":
            mask=0
        elif name=="any":
            mask=all_bits
        else:
            mask=all_bits
            for atom in name.split("+"):
                mask&=atoms[atom]
        masks[name]=mask
    def masked_targets(side):
        return [[t & side_bits[side] for t in pair] for pair in targets]
    admits,ua=frontier("admit",masks,masked_targets(2))
    vetoes,uv=frontier("veto",masks,masked_targets(4))
    ranking=[]
    for av,an in admits:
        for vv,vn in vetoes:
            total=tuple(x+y for x,y in zip(av,vv))
            sf,sa=total[0]+total[2],total[1]+total[3]
            cf,ca=total[4:]
            worse=min(t*(WEIGHT//n) for t,n in zip(total[:4],SIZES))
            affine_t4=sa+old_vs_t4_affine
            rule="admit__"+an+"__veto__"+vn
            key=(max(0,-cf*(WEIGHT//POOLED[0]),-ca*(WEIGHT//POOLED[1])),
                 worse<=0,-min(worse,affine_t4*(WEIGHT//POOLED[1])),-worse,
                 -(sf*(WEIGHT//POOLED[0])+sa*(WEIGHT//POOLED[1])),
                 -(cf*(WEIGHT//POOLED[0])+ca*(WEIGHT//POOLED[1])),length(an)+length(vn),rule)
            ranking.append((key,total,affine_t4))
    ranking.sort()
    return ranking,dict(regions_per_side=len(masks),legal_pairs=len(masks)**2,
                        unique_effect_vectors=[ua,uv],frontier_sizes=[len(admits),len(vetoes)],
                        frontier_pairs=len(ranking),old_minus_t4_affine=old_vs_t4_affine)


def fit(path,out):
    with gzip.open(path,"rt",newline="") as f:
        rows=list(csv.DictReader(f))
    ranked,search=rank(rows)
    out.mkdir(parents=True,exist_ok=False)
    ranking=out/"frontier.csv.gz"
    with prior.common.compressed(ranking) as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("rank","rule","strict_initial_familiar","strict_initial_affine","strict_geometry_familiar",
                    "strict_geometry_affine","coarse_familiar","coarse_affine","strict_vs_t4_affine"))
        for i,(key,scores,aff) in enumerate(ranked,1):
            w.writerow((i,key[-1],*scores,aff))
    key,scores,aff=ranked[0]
    rule=key[-1]
    selection=dict(winner=rule,predicates=solver.parse(rule),search=search,groups=GROUPS,group_sizes=SIZES,
                   different_cases=len(rows),development_deltas=scores,affine_strict_vs_t4=aff,
                   all_four_development_panels_positive=not key[1],coarse_eligible=key[0]==0,
                   audit_replay_calls=sum(int(r["budget"])*2 for r in rows),data_sha256=sha(path),
                   frontier_sha256=sha(ranking),source_sha256={p:sha(ROOT/p) for p in SOURCES})
    with (out/"selection.json").open("x") as f:
        json.dump(selection,f,indent=2,allow_nan=False)
        f.write("\n")
    print(rule,scores,aff,search,flush=True)


def load_lock(path,digest):
    if sha(path)!=digest:
        raise ValueError("unexpected selection hash")
    data=json.loads(path.read_text())
    if data["source_sha256"]!={p:sha(ROOT/p) for p in SOURCES} or json.loads(json.dumps(
            solver.parse(data["winner"])))!=data["predicates"]:
        raise ValueError("source or predicates differ from the frozen selection")
    return data["winner"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("extract","fit"))
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    (extract if a.action=="extract" else fit)(a.input,a.output)
