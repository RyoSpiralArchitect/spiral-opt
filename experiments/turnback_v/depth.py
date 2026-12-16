"""Attribute each existing depth-only target to the first failed condition after confirmation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import struct

from experiments import flank_reopen
from experiments.affine_finish.common import sha, write_json
from experiments.affine_finish.solver import PAIR
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.measured_v import geometry
from experiments.three_valleys.prepare import PARAM
from experiments.turnback_v import HERE, contrast, design, evidence, ledger
from experiments.turnback_v.score import DETAIL

STAGES = ("no_offer","different_255","no_improvement","not_below_prediction","outside_response",
          "outside_contrast","recovered")


def diagnose(job):
    key, raw = job
    i,s,pc,vc,pad = ledger.QUERY.unpack(key)
    assert s in (30,31) and pc<2<=vc and pad==0
    par = PARAM.unpack(raw)
    tick,f,w,r = design.CELLS[s]
    assert (tick,f,r)==(1,0,2)
    fn = design.objective(par,f,w,r)
    parent, trace = measured(flank_reopen.run,119,fn,tick/8)
    d = parent["decision"]
    assert d["offer"]["curvature"] and not d["use_v"]
    paid = parent["observations"]
    v = d["offer"]["vertex"]
    assert v != paid[-1][0]
    vy = fn(v)
    depth = shape(par[0],r)[1]
    pg = parent["fun"]+depth
    vg = min(vy,min(y for _,y in paid[:255]))+depth
    assert (ledger.grade(pg),ledger.grade(vg)) == (pc,vc)
    g = geometry.offer(paid[:254],(-16.,16.),math.nan)
    response = evidence(paid[:255],(-16.,16.),d,paid[-1][0])
    x,y = paid[254]
    stage = "no_offer"
    row = b""
    if g is not None:
        if g["probe"] != x:
            stage = "different_255"
        elif not y < g["y"]:
            stage = "no_improvement"
        elif response is None:
            stage = "not_below_prediction"
            assert y>=g["predicted"] or not math.isfinite((y-g["predicted"])/g["drop"]) or (y-g["predicted"])/g["drop"]==0
        else:
            z = contrast.value(paid)
            row = ledger.record(i,s,pc,vc,response,pg,vg)+struct.pack("<d",-1. if z is None else z)
            a,b = response["response"],response["flags"]
            if not design.use(30,a,b):
                stage = "outside_response"
            elif not contrast.accepts(1478,a,b,z):
                stage = "outside_contrast"
            else:
                stage = "recovered"
    assert bool(row) == (response is not None)
    example = dict(center=i,slot=s,paid_255=x,proposed_255=g["probe"] if g else None,
                   observed=y,previous_min=min(t for _,t in paid[:254]),predicted=g["predicted"] if g else None,
                   parent_gap=pg,vertex_gap=vg,trace_sha256=parent["trace_sha256"])
    digest = hashlib.sha256(key+raw+trace+PAIR.pack(v,vy)+stage.encode()).digest()
    offset = None
    if stage=="different_255":
        xs = sorted(x for x,_ in paid[:254])
        j = xs.index(g["bottom"])
        delta = abs(x-g["probe"])
        offset = dict(slot=s,absolute=delta,by_width=delta/w,by_advance=delta/abs(g["probe"]-g["bottom"]),
                      inside=xs[j-1]<x<xs[j+1],same_side=(x-g["bottom"])*(g["probe"]-g["bottom"])>0,
                      improved=y<g["y"])
    return stage, digest, row, example, offset


def distances(rows):
    # Nearest-rank percentiles. Width is known to the retrospective analysis only.
    n = len(rows)
    summaries = {}
    if n:
        for name in ("absolute","by_width","by_advance"):
            ordered = sorted(row[name] for row in rows)
            summaries[name] = {str(q):ordered[(q*n-1)//100] for q in (1,10,25,50,75,90,99,100)}
    return dict(cases=n,inside=sum(r["inside"] for r in rows),same_side=sum(r["same_side"] for r in rows),
                improved=sum(r["improved"] for r in rows),percentiles=summaries)


def attribution(folder, params, keys, report, out, workers, offsets=None):
    score = json.loads(report.read_text())
    panel = score["panel"]
    assert sha(params) == json.loads((HERE/"results/parameters.json").read_text())["panels"][panel]["sha256"]
    assert sha(folder/(panel+".rows")) == score["stream_sha256"]["rows"]
    assert sha(folder/(panel+".groups")) == score["stream_sha256"]["groups"]
    subset = [DETAIL.pack(*r) for r in DETAIL.iter_unpack((folder/(panel+".rows")).read_bytes())
              if r[1] in (30,31) and r[2]<2<=r[3]]
    data = keys.read_bytes()
    jobs = []
    previous = (-1,-1)
    with params.open("rb") as fp:
        for record in ledger.QUERY.iter_unpack(data):
            i, s = record[:2]
            assert previous < (i,s) and i<score["centers"]
            previous = i,s
            fp.seek(i*PARAM.size)
            jobs.append((ledger.QUERY.pack(*record),fp.read(PARAM.size)))
    expected = score["policies"]["guarded"]["depth"]["targets"]
    assert len(jobs)==expected
    counts = {s:dict.fromkeys(STAGES,0) for s in (30,31)}
    examples = {}
    h = hashlib.sha256()
    negative, differing = [], []
    with ProcessPoolExecutor(workers) as pool:
        for stage, digest, row, ex, offset in pool.map(diagnose,jobs,chunksize=32):
            h.update(digest)
            counts[ex["slot"]][stage] += 1
            examples.setdefault(stage,ex)
            if row:
                negative.append(row)
            if offset:
                differing.append(offset)
    assert negative == subset
    for s,c in counts.items():
        ref = score["per_slot"][s]
        assert ref["guarded"]["targets"]==sum(c.values())
        assert ref["response"]["strict"]["gained"]==c["recovered"]+c["outside_contrast"]
        assert ref["guarded"]["strict"]["gained"]==c["recovered"]
    assert len(negative)==score["policies"]["negative"]["depth"]["strict"]["gained"]
    extras = sum(score["per_slot"][s]["distinct"] for s in counts)
    write_json(out,dict(panel=panel,score_sha256=sha(report),queries_sha256=sha(keys),ordered_sha256=h.hexdigest(),
                        repeated_cases=2*score["centers"],extra_endpoints=extras,
                        repeated_calls=2*score["centers"]*256+extras,
                        targets=len(jobs),public_replay_calls=len(jobs)*257,verified_negative_rows=len(negative),
                        first_failed_condition={k:sum(c[k] for c in counts.values()) for k in STAGES},
                        by_slot=counts,examples=examples))
    if offsets:
        assert len(differing)==sum(c["different_255"] for c in counts.values())
        write_json(offsets,dict(panel=panel,depth_sha256=sha(out),rechecked_calls=len(jobs)*257,
                                overall=distances(differing),by_slot={
                                   s:distances([row for row in differing if row["slot"]==s]) for s in counts}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","params","keys","report","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--offsets",type=Path)
    a = p.parse_args()
    attribution(a.folder,a.params,a.keys,a.report,a.out,a.workers,a.offsets)
