"""Recover the measured actions from the old panels, and extend familiar development coverage."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.affine_finish import common as c, study as old
from experiments.flank_gate import solver

RESULTS=Path(__file__).with_name("results")
SOURCES=(*old.SOURCES,"experiments/flank_gate/solver.py","experiments/flank_gate/development.py","experiments/flank_gate/fit.py")
COHORTS=("familiar","expanded","affine-a","affine-b")
COUNTS={"familiar":32768,"expanded":131072,"affine-a":98304,"affine-b":98304}
FIELDS=("cohort","block","family","width","budget","coarse","strict",*solver.GEOMETRY,"case_sha256")


def source(cohort):
    expanded=cohort=="expanded"
    return (c.ROOT/"experiments/gate_correction/results/confirm" if expanded else c.ROOT/"experiments/affine_finish/results"/cohort)


def differences(pg,vg):
    return tuple(int(vg<=q)-int(pg<=q) for _,q in c.LEVELS)


def read_cases(cohort,raw):
    archive=source(cohort)
    meta=json.loads((archive/"summary.json").read_text())
    c.require(c.sha(raw)==meta["raw_sha256"] and c.sha(archive/"blocks.json.gz")==meta["blocks_sha256"],"historical checksum mismatch")
    domain="affine" if cohort.startswith("affine") else "familiar"
    blocks=c.read_json_gz(archive/"blocks.json.gz")[domain][:COUNTS[cohort]]
    cells=c.expected_cells(domain)
    jobs=[]
    with gzip.open(raw,"rt",newline="") as stream:
        records=csv.DictReader(stream)
        for block in blocks:
            refs=[]
            for j,(family,width,budget) in enumerate(cells):
                r=next(records)
                c.require((int(r["block"]),r["family"],float(r["width"]),int(r["budget"]))==(block["id"],family,width,budget),
                          "wrong historical order")
                if cohort=="expanded":
                    cutoff=int(r["candidate_cutoff"])
                    ref=(float(r[f"t{cutoff}_x"]),float(r["candidate_gap"]),cutoff,None,None)
                else:
                    pg,vg=float(r["parent_gap"]),float(r["candidate_gap"])
                    if differences(pg,vg)==(0,0):
                        continue
                    ref=(float(r["parent_x"]),pg,int(r["cutoff"]),float(r["candidate_x"]),vg)
                refs.append((j,ref))
            jobs.append((block,refs))
        if cohort!="expanded":
            c.require(next(records,None) is None,"extra historical cases")
    return jobs,domain,meta


def replay(cohort,block,cell,ref):
    family,width,budget=cell
    f,bounds,minimum,scale=c.make_case(block,family,width)
    parent,paid,buf=c.public_parent(f,bounds,budget)
    px,pg,k,vx,vg=ref
    c.require((parent["x"],c.gap(parent["fun"],minimum,scale),parent["chosen_cutoff"])==(px,pg,k),"parent replay differs")
    native,ny=paid[-1]
    points=dict(paid[:-1])
    shape=solver.finish.valley(points,bounds,budget)
    proposal=solver.finish.coordinates(shape,points,native)[solver.finish.ACTIONS.index(("symmetric",1.))]
    extra=int(proposal!=native)
    y=f(proposal) if extra else ny
    prefix_best=min(paid[:-1],key=lambda pair:pair[1])
    vbest=(proposal,y) if y<prefix_best[1] else prefix_best
    gap=c.gap(vbest[1],minimum,scale)
    if vx is not None:
        c.require((vbest[0],gap)==(vx,vg),"stored V outcome differs")
    coarse,strict=differences(pg,gap)
    h=hashlib.sha256(b"spiral-opt/flank-gate/development/v1\0"+hashlib.sha256(buf).digest()+bytes.fromhex(parent["trace_sha256"]))
    h.update(solver.finish.PAIR.pack(proposal,y))
    row=None
    if coarse or strict:
        evidence=solver.valley(points,bounds,budget)
        c.require(evidence is not None and extra,"different hits without a new last coordinate")
        values={name:getattr(evidence,name) for name in solver.GEOMETRY}
        h.update(solver.finish.canonical(values))
        row=dict(cohort=cohort,block=block["id"],family=family,width=width,budget=budget,coarse=coarse,strict=strict,
                 **values,case_sha256=h.hexdigest())
    return row,h.digest(),extra


def part(folder,start,data,domain,cohort):
    cells=c.expected_cells(domain)
    acc=Counter()
    with c.compressed(folder/"differences.csv.gz") as ds,c.compressed(folder/"blocks.csv.gz") as bs:
        dif=csv.DictWriter(ds,FIELDS,lineterminator="\n")
        receipts=csv.writer(bs,lineterminator="\n")
        if start==0:
            dif.writeheader()
            receipts.writerow(("block","replayed","parent_paid","extra_calls","discordant","sha256"))
        for block,refs in data:
            h=hashlib.sha256(solver.finish.canonical([cohort,block]))
            base=extra=nz=0
            for index,ref in refs:
                row,digest,n=replay(cohort,block,cells[index],ref)
                h.update(bytes([index])+digest)
                if row:
                    dif.writerow(row)
                    nz+=1
                    for name in ("strict","coarse"):
                        direction=row[name]
                        acc[name+"_v_only"]+=direction>0
                        acc[name+"_p_only"]+=direction<0
                base+=cells[index][2]
                extra+=n
            receipts.writerow((block["id"],len(refs),base,extra,nz,h.hexdigest()))
            acc.update(cases=16,replayed=len(refs),parent_paid=base,extra_calls=extra,discordant=nz)
    return acc


def run(cohort,raw,out,workers):
    jobs,domain,meta=read_cases(cohort,raw)
    config=dict(cohort=cohort,domain=domain,blocks=len(jobs),raw_input_sha256=meta["raw_sha256"],
                blocks_input_sha256=meta["blocks_sha256"],sources=c.source_hashes(SOURCES))
    with c.stage(out,config) as identity:
        shards=c.run_shards(part,out,identity,jobs,(domain,cohort),workers)
        totals=Counter()
        for item in shards:
            totals.update(item["counts"])
        c.require(totals["cases"]==len(jobs)*16,"wrong development sample size")
        if cohort!="expanded":
            for q,_ in c.LEVELS:
                pair=meta["groups"]["all"][q]["paired"]["parent"]
                c.require((totals[q+"_v_only"],totals[q+"_p_only"])==(pair["saved"],pair["lost"]),"historical hits differ")
        files={n:c.concatenate(out,shards,n) for n in ("differences.csv.gz","blocks.csv.gz")}
        c.write_json(out/"summary.json",dict(**config,counts=totals,files=files))
        print(cohort,dict(totals),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",choices=COHORTS); p.add_argument("raw",type=Path); p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    run(a.cohort,a.raw,a.output,a.workers)
