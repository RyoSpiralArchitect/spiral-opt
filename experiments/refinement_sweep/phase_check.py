"""Independent replication of the geometry-only contrast observed among neighbors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
import numpy as np
from cases import make_case, cells
from experiments.strategy_sweep import panel as archived_panel
from spiral_refine import run_id

N = 2048
START = 2048
SEED = 202612046101
DESIGN = cells("confirm")
IDS = tuple("k4-r12-" + layout + "-infill-parabolic-equal" for layout in ("end", "shift"))
HEADER = ("block", "family", "width", "budget", "route", "x", "fun", "gap", "physical")


def per_block(block):
    block = dict(block, split="confirm")
    rows = []
    for family, width, budget in DESIGN:
        objective, bounds, minimum, scale = make_case(block, family, width)
        for route in IDS:
            calls, best = 0, math.inf
            def counted(x):
                nonlocal calls, best
                if not bounds[0] <= x <= bounds[1] or calls >= budget:
                    raise RuntimeError("cap or bounds violation")
                y = objective(x)
                calls += 1
                best = min(best,y)
                return y
            result = run_id(route, counted, bounds, budget)
            x, f = result["x"], result["fun"]
            gap = (f-minimum)/scale
            if calls != result["physical"] or not (math.isfinite(gap) and gap >= -1e-11 and best == f == objective(x)):
                raise RuntimeError("evaluation ledger mismatch")
            rows.append((block["id"], family,width,budget,route,x,f,max(0.0,gap),calls))
    return rows


def readout(data, names, draws):
    balanced = np.array([sum(1 for c in names if c[0]==cell[0]) for cell in names], dtype=float)
    weight = 1/balanced
    weight /= weight.sum()
    rates = {}
    for tag, col in (("end",0),("shift",1)):
        rates[tag] = dict(target=float(np.average((data[:,:,col,0]<=.01).mean(axis=0),weights=weight)),
                          strict=float(np.average((data[:,:,col,0]<=.001).mean(axis=0),weights=weight)),
                          physical=float(np.average(data[:,:,col,1].mean(axis=0),weights=weight)))
    for threshold, label in ((.01,"gain"),(.001,"strict_gain")):
        hits = (data[:,:,:,0] <= threshold).astype(np.int8)
        delta = np.average(hits[:,:,1]-hits[:,:,0],axis=1,weights=weight)
        rates[label] = float(delta.mean())
        rates[label+"_ci95"] = np.quantile(delta[draws].mean(axis=1), [.025,.975]).tolist()
    return rates


def run(args):
    if args.output.resolve()==args.summary.resolve() or args.summary.exists() or args.output.exists() or args.workers<1:
        raise ValueError("provide new distinct outputs and a positive worker count")
    blocks = archived_panel.make_blocks("holdout", START+N)[START:]
    data = np.full((N,len(DESIGN),len(IDS),2), np.nan)
    indices = {tuple(c):i for i,c in enumerate(DESIGN)}
    with args.output.open("xb") as binary:
        with gzip.GzipFile(filename="",fileobj=binary, mode="wb",mtime=0,compresslevel=4) as comp:
            with io.TextIOWrapper(comp, encoding="utf8", newline="") as stream:
                writer = csv.writer(stream,lineterminator="\n")
                writer.writerow(HEADER)
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for batch in pool.map(per_block,blocks):
                        for row in batch:
                            block,f,w,b,route,_,_,gap,calls = row
                            dest=data[block-START,indices[f,w,b],IDS.index(route)]
                            if not np.isnan(dest[0]):
                                raise ValueError("duplicate case")
                            dest[:] = gap,calls
                        writer.writerows(batch)
    if not np.isfinite(data).all():
        raise ValueError("missing cases")
    draws=np.random.default_rng(SEED).integers(0,N,size=(5000,N))
    global_result=readout(data,DESIGN,draws)
    gain=global_result["gain"]
    low,high=global_result["gain_ci95"]
    if gain>=.005 and low>0:
        decision="shift advantage replicated"
    elif gain<=-.005 and high<0:
        decision="endpoint-grid advantage"
    elif low>=-.005 and high<=.005:
        decision="interval within practical equivalence band"
    else:
        decision="inconclusive at the prespecified margin"
    families={}
    for family in sorted({c[0] for c in DESIGN}):
        ix=[i for i,c in enumerate(DESIGN) if c[0]==family]
        families[family]=readout(data[:,ix],[DESIGN[i] for i in ix],draws)
    with args.output.open("rb") as stream:
        raw_hash=hashlib.file_digest(stream,"sha256").hexdigest()
    sources=[Path(__file__),HERE/"PHASE_PROTOCOL.md",HERE/"cases.py",ROOT/"experiments/strategy_sweep/panel.py",ROOT/"spiral_refine.py"]
    summary=dict(rows=int(np.prod(data.shape[:3])),blocks=N,route_ids=IDS,source_stream="archived holdout",block_start=START,
                 block_end_exclusive=START+N,bootstrap_seed=SEED,bootstrap_draws=5000,global_result=global_result,
                 families=families,decision=decision,cost_total=int(data[:,:,:,1].sum()),raw_sha256=raw_hash,
                 sources_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    with args.summary.open("x") as stream:
        json.dump(summary,stream,indent=2)
        stream.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("--workers",type=int,default=6)
    run(p.parse_args())
