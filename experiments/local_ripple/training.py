"""Extract the complete historical disagreement set and rank the frozen local geometry grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction
import gzip
import hashlib
import json
import mmap
from pathlib import Path

from experiments.affine_finish.common import compressed, sha, write_json
from experiments.three_valleys import design as old, prepare, replay
from experiments.budget_three_valleys import design as recent
from experiments.local_ripple import geometry

ROOT=Path(__file__).resolve().parents[2]
CAMPAIGNS={"three_valleys":old.PANELS, "budget_three_valleys":recent.PANELS}
COLS=["campaign","panel","center","cell","flags","strict","coarse","prefix_sha256"]+[
    f"{k}@{r:g}" for r in geometry.RADII for k in geometry.METRICS]


def delta(code):
    t2,t4,v=code&3,(code>>2)&3,(code>>4)&3
    parent=t4 if code&64 else t2
    if code&128 or not code&256 or not code&512:
        return 0,0
    return int(v>=2)-int(parent>=2), int(v>=1)-int(parent>=1)


CHANGE={i:delta(i) for i in range(1024) if any(delta(i))}


def extract_panel(job):
    campaign,panel,data=job
    domain=panel.split("-")[0]
    grid=old.cells(domain)
    n,_=CAMPAIGNS[campaign][panel]
    archived=ROOT/"experiments"/campaign/"results"
    summary=json.loads((archived/(panel+".json")).read_text())
    ppath=data/(panel+".params")
    raw=data/(panel+".bin")
    stride=len(grid)*3+32
    if (sha(raw)!=summary["raw_sha256"] or sha(ppath)!=summary["parameters_sha256"] or
            raw.stat().st_size!=n*stride or ppath.stat().st_size!=n*prepare.PARAM.size):
        raise ValueError("historical data differs: "+campaign+"/"+panel)
    rows=[]
    cells=[(j,c) for j,c in enumerate(grid) if c[2]==256]
    with ppath.open("rb") as pf, raw.open("rb") as rf, mmap.mmap(rf.fileno(),0,access=mmap.ACCESS_READ) as source:
        for i in range(n):
            for j,c in cells:
                at=i*stride+3*j
                flags=source[at] | source[at+1]<<8
                if flags not in CHANGE:
                    continue
                pf.seek(i*prepare.PARAM.size)
                block=prepare.unpack_block(prepare.PARAM.unpack(pf.read(prepare.PARAM.size)),domain)
                code,ledger=replay.replay_case(block,c)
                if source[at:at+3]!=code:
                    raise ValueError(f"{campaign}/{panel}/{i}/{j}: physical replay disagrees")
                budget=c[2]
                prefix=ledger[:16*(budget-4)]
                tail=16*(budget-4)+int(bool(flags&64))*64
                prefix+=ledger[tail:tail+48]
                points=dict(replay.PAIR.iter_unpack(prefix))
                assert len(points)==budget-1
                _,bounds,_,_=old.make_case(block,c[0],c[1])
                features=[v for r in geometry.RADII for v in geometry.features(points,bounds,budget,r)]
                rows.append((campaign,panel,i,j,flags,*CHANGE[flags],hashlib.sha256(prefix).hexdigest(),*features))
    print(campaign,panel,len(rows),flush=True)
    return rows


def extract(first,second,out):
    jobs=[(group,panel,folder) for group,folder in zip(CAMPAIGNS,(first,second),strict=True) for panel in CAMPAIGNS[group]]
    with ProcessPoolExecutor(max_workers=12) as pool, compressed(out/"features.csv.gz") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(COLS)
        for rows in pool.map(extract_panel,jobs):
            writer.writerows(rows)


def bitset(ids):
    result=0
    for i in ids:
        result|=1<<i
    return result


def select(out):
    with gzip.open(out/"features.csv.gz","rt",newline="") as f:
        rows=list(csv.DictReader(f))
    # Immutable signed hit masks are sufficient to evaluate every tested gate.
    panels=[(k,p) for k,config in CAMPAIGNS.items() for p in config]
    weights={}
    for idx in panels:
        mask=[i for i,row in enumerate(rows) if (row["campaign"],row["panel"])==idx]
        weights[idx]=[bitset(i for i in mask if int(rows[i][level])==sign)
                      for level in ("strict","coarse") for sign in (1,-1)]
    atoms={}
    for r in geometry.RADII:
        for k in geometry.METRICS:
            values=[float(row[f"{k}@{r:g}"]) for row in rows]
            for t in geometry.THRESHOLDS[k]:
                atoms[r,k,t]=bitset(i for i,v in enumerate(values) if v>=t)
    stats=[]
    for r,terms in geometry.rules():
        bits=0
        for k,t in terms:
            bits|=atoms[r,k,t]
        fractions=[]
        strict=coarse=misses=other_losses=0
        effects=[]
        for group,panel in panels:
            saved,lost,cs,cl=[(bits&m).bit_count() for m in weights[group,panel]]
            net=saved-lost
            effects.extend((net,cs-cl,lost,cl))
            if panel.startswith("familiar"):
                a,b=weights[group,panel][:2]
                opportunity=a.bit_count()-b.bit_count()
                if opportunity<=0:
                    raise ValueError("positive historical opportunity required")
                fractions.append(Fraction(net,opportunity))
                strict+=net
                coarse+=cs-cl
                misses+=int(net<=0)+int((cs-cl)*10000<=-CAMPAIGNS[group][panel][0]*8)
            else:
                misses+=int(lost>0)+int(cl>0)
                other_losses+=lost+cl
        rule=(r,terms)
        label=geometry.name(rule)
        rank=(misses,other_losses,-min(fractions),-strict,-coarse,len(terms),r,
              tuple(geometry.METRICS.index(k) for k,t in terms),tuple(-t for k,t in terms),label)
        stats.append((rank,[label,misses,other_losses,str(min(fractions)),strict,coarse,*effects]))
    stats.sort(key=lambda item:item[0])
    fields=["rule","missed_conditions","smooth_affine_losses","worst_familiar_recovery","familiar_strict","familiar_coarse"]
    fields += [f"{g}/{p}/{k}" for g,p in panels for k in ("strict_net","coarse_net","strict_lost","coarse_lost")]
    with compressed(out/"scores.csv.gz") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(row for _,row in stats)
    rank,best=stats[0]
    winner=best[0]
    radius,terms=geometry.rule_table()[winner]
    sizes={g+"/"+p:dict(cases=CAMPAIGNS[g][p][0]*len(old.cells(p.split("-")[0])),
                         affected=sum((row["campaign"],row["panel"])==(g,p) for row in rows),
                         available_256_strict=weights[g,p][0].bit_count()-weights[g,p][1].bit_count(),
                         selected=dict(zip(("strict_net","coarse_net","strict_lost","coarse_lost"),
                                           best[6+4*i:10+4*i],strict=True))) for i,(g,p) in enumerate(panels)}
    result=dict(winner=winner,radius=radius,atoms=terms,eligible=best[1]==0,rules=len(stats),
                eligible_rules=sum(r[0]==0 for r,_ in stats),historical_cases=sum(v["cases"] for v in sizes.values()),
                replayed_disagreements=len(rows),panels=sizes,worst_familiar_recovery=best[3],
                files={f:sha(out/f) for f in ("features.csv.gz","scores.csv.gz")},
                sources={f:sha(Path(__file__).with_name(f)) for f in ("geometry.py","training.py","PROTOCOL.md")})
    write_json(out/"selection.json",result)
    print(winner, result["eligible_rules"], result["worst_familiar_recovery"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--extract",nargs=2,type=Path,metavar=("THREE_DATA","BUDGET_DATA"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.extract:
        extract(*args.extract,args.output)
    select(args.output)
