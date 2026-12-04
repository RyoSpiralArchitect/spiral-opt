"""Score registered two-flank rules on every historical case whose hit can change."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction
import gzip
import hashlib
import json
import mmap
from pathlib import Path

from experiments.affine_finish.common import compressed, gap, sha, write_json
from experiments.affine_finish.solver import PAIR
from experiments.three_valleys import prepare, replay
from experiments.veto_finish import design as old, shapes
from experiments.bilateral_finish import design, geometry

ARCHIVE=Path(shapes.__file__).with_name("results")
PANELS=("familiar-a","familiar-b","shape-a","shape-b")
GROUPS=tuple((f,r) for f in design.FAMILIES for r in ("a","b"))
COLUMNS=[f"{m}{d}_{s}" for m,d in geometry.SPECS for s in ("toward","away")]


def verify_case(block,cell,expected):
    family,width,budget=cell
    obj,bounds,minimum,scale=design.objective(block,family,width)
    runs=[replay.recorded(entry,obj,bounds,budget) for entry in shapes.ARMS]
    categories=[]
    for result,_ in runs:
        val=gap(result["fun"],minimum,scale)
        categories.append((val<=.01)+(val<=.001))
    assert tuple(categories)==expected
    (p,pr),(v,vr),(c,cr),(j,jr)=runs
    assert pr==jr and vr==cr and pr[:-16]==vr[:-16] and pr[-16:]!=vr[-16:]
    assert j["decision"]["final_offer"]["veto"] and j["decision"]["native"]==PAIR.unpack(pr[-16:])[0]
    coord=PAIR.unpack(vr[-16:])[0]
    prefix=pr[:-16]
    assert j["decision"]["final_offer"]["curvature_pick"]==coord
    values=geometry.evidence(dict(PAIR.iter_unpack(prefix)),coord)
    return hashlib.sha256(prefix).hexdigest(),[x for row in values for x in row]


def extract_panel(job):
    name,data=job
    shape=name.startswith("shape")
    summary=json.loads((ARCHIVE/(name+".json")).read_text())
    params=json.loads((ARCHIVE/"parameters.json").read_text())["panels"][name]
    raw=data/(name+".bin")
    par=data/(name+".params")
    grid=old.SHAPE_CELLS if shape else old.base.cells("familiar")
    stride=40 if shape else 80
    assert raw.stat().st_size==stride*params["centers"] and sha(raw)==summary["raw_sha256"]
    assert sha(par)==params["sha256"] and par.stat().st_size==params["centers"]*104
    rows=[]
    with raw.open("rb") as f, par.open("rb") as pf, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buf:
        verified=set()
        for j,(family,width,budget) in enumerate(grid):
            if budget!=256 or family not in design.FAMILIES:
                continue
            s=2 if shape else 3
            hi=buf[s*j+1::stride]
            lo=buf[s*j::stride]
            for i,h in enumerate(hi):
                if not h & (2 if shape else 64):
                    continue
                code=lo[i]
                if shape:
                    p,v,c,z=((code>>(2*k))&3 for k in range(4))
                    assert p==z and v==c
                else:
                    p=(code>>2 if code&64 else code)&3
                    v=(code>>4)&3
                if p==v:
                    continue
                pf.seek(i*104)
                packed=pf.read(104)
                if shape and i not in verified:
                    assert shapes.part((name,i,packed))==buf[i*stride:(i+1)*stride]
                    verified.add(i)
                block=prepare.unpack_block(prepare.PARAM.unpack(packed),"familiar")
                digest,evidence=verify_case(block,grid[j],(p,v,v,p))
                ds=int(v==2)-int(p==2)
                dc=int(v>=1)-int(p>=1)
                rows.append((name,family,i,j,width,ds,dc,digest,*evidence))
    for family in (("linear_well","quadratic_well") if shape else ("ripple_decoy",)):
        for k,level in enumerate(("strict","coarse"),5):
            ref=summary["groups"][family][level] if shape else summary["groups"][family+"/256"][level]["against"]["curvature"]
            assert sum(r[1]==family and r[k]==1 for r in rows)==ref["lost"]
            assert sum(r[1]==family and r[k]==-1 for r in rows)==ref["saved"]
    print(name,len(rows),flush=True)
    return sorted(rows,key=lambda row:row[2:4])


def bits(indices):
    return sum(1<<i for i in indices)


def selection(out):
    with gzip.open(out/"features.csv.gz","rt") as f:
        rows=list(csv.DictReader(f))
    weights={}
    for family,rep in GROUPS:
        idx=[i for i,r in enumerate(rows) if r["family"]==family and r["panel"].endswith(rep)]
        weights[family,rep]=tuple(bits(i for i in idx if int(rows[i][level])==sign)
                                  for level in ("strict","coarse") for sign in (1,-1))
    opp=[weights["linear_well",r][0].bit_count() for r in ("a","b")]
    assert opp==[24,30]
    tests={}
    for model,depth in geometry.SPECS:
        for side in ("toward","away"):
            values=[float(r[f"{model}{depth}_{side}"]) for r in rows]
            for t in geometry.LEVELS:
                tests[model,depth,side,t]=bits(i for i,a in enumerate(values) if a>=t)
    scored=[]
    for rule in (None,*geometry.rules()):
        chosen=0
        if rule is not None:
            m,x,y,a,b=rule.model,rule.toward_depth,rule.away_depth,rule.a,rule.b
            if rule.ordered:
                chosen=(tests[m,x,"toward",a]&tests[m,y,"away",a]) & (tests[m,x,"toward",b]|tests[m,y,"away",b])
            else:
                chosen=tests[m,x,"toward",a]&tests[m,y,"away",b]
        effects={group:tuple((chosen&w).bit_count() for w in mask) for group,mask in weights.items()}
        allowed=True
        linear=[]; coarse=0; remaining=0; lost={"quadratic_well":0,"ripple_decoy":0}
        for (family,rep),(s,l,c,k) in effects.items():
            if family=="linear_well":
                allowed &= l==0 and k==0
                linear.append(s-l); coarse+=c-k
            else:
                allowed &= s>=l and c>=k
                remaining+=s-l; lost[family]+=l
        fraction=min(Fraction(net,den) for net,den in zip(linear,opp,strict=True))
        key=rule.id if rule else "keep-veto"
        depth=rule.toward_depth+rule.away_depth if rule else 0
        rank=(not allowed,-fraction,-sum(linear),lost["quadratic_well"],lost["ripple_decoy"],-coarse,-remaining,
              depth,geometry.MODELS.index(rule.model) if rule else 0,not rule.ordered if rule else False,key)
        scored.append((rank,rule,(key,int(allowed),str(fraction),*(v for e in effects.values() for v in e))))
    scored.sort(key=lambda item:item[0])
    with compressed(out/"scores.csv.gz") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["id","qualified","worst_linear_fraction",
                         *(f"{family}/{rep}/{k}" for family,rep in GROUPS for k in ("strict_saved","strict_lost","coarse_saved","coarse_lost"))])
        writer.writerows(row for _,_,row in scored)
    rank,rule,best=scored[0]
    all_ids=[]
    for row in rows:
        if row["family"]!="linear_well" or row["strict"]!="1":
            continue
        vals=[(float(row[f"{m}{d}_toward"]),float(row[f"{m}{d}_away"])) for m,d in geometry.SPECS]
        all_ids.append(dict(panel=row["panel"],center=int(row["center"]),width=float(row["width"]),cell=int(row["cell"]),
                            both_positive=all(v>0. for v in vals[0]),recovered=geometry.retains(rule,vals),
                            prefix_sha256=row["prefix_sha256"]))
    write_json(out/"historical-linear.json",all_ids)
    effects={f"{family}/{rep}":dict(zip(("strict_saved","strict_lost","coarse_saved","coarse_lost"),
                                       best[3+4*j:7+4*j],strict=True)) for j,(family,rep) in enumerate(GROUPS)}
    chosen=dict(rule=vars(rule) if rule else None,id=best[0],rules=len(scored),qualified=sum(not r[0] for r,_,_ in scored),
                worst_linear_fraction=best[2],unrestricted_worst_linear_fraction=str(max(-r[1] for r,_,_ in scored)),
                scanned_target_cases=2*(5242880*2+16384*4),replayed_disagreements=len(rows),effects=effects,
                supported_linear_losses={r:sum(i["both_positive"] for i in all_ids if i["panel"].endswith(r)) for r in ("a","b")},
                files={n:sha(out/n) for n in ("features.csv.gz","scores.csv.gz","historical-linear.json")},
                sources={n:sha(Path(__file__).with_name(n)) for n in ("geometry.py","design.py","training.py","PROTOCOL.md")})
    write_json(out/"selection.json",chosen)
    print(chosen["id"],chosen["qualified"],chosen["worst_linear_fraction"],effects,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--extract",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.extract:
        with ProcessPoolExecutor(max_workers=4) as pool, compressed(args.out/"features.csv.gz") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(["panel","family","center","cell","width","strict","coarse","prefix_sha256",*COLUMNS])
            for rows in pool.map(extract_panel,[(name,args.extract) for name in PANELS]):
                writer.writerows(rows)
    selection(args.out)
