"""Replay each negative endpoint, then diagnose the displacement using the known test landscape."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from experiments.affine_finish.common import sha, write_json
from experiments.affine_finish.solver import PAIR
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.three_valleys.prepare import PARAM
from experiments.turnback_v import HERE, design, ledger, run
from experiments.turnback_v.score import DETAIL


def displacement(r):
    return -r/(2*(1-r))


def inspect(job):
    raw, record = job
    i, s, pc, vc, flags, r, predicted, drop, pg, vg, z = record
    tick, family, w, regime = design.CELLS[s]
    p = PARAM.unpack(raw)
    fun = design.objective(p, family, w, regime)
    result, trace = measured(run,"negative",fun,tick/8)
    policy = result["decision"]
    evidence = policy["evidence"]
    assert policy["changed"] and evidence is not None
    paid = result["observations"]
    planned = policy["planned"]
    old_y = fun(planned)
    depth = shape(p[0],regime)[1]
    observed = min(old_y,paid[254][1])+depth
    alternative = result["fun"]+depth
    assert ledger.record(i,s,pc,vc,evidence,observed,alternative) == ledger.ROW.pack(*record[:-1])
    assert pc == ledger.grade(observed) and vc == ledger.grade(alternative)
    c = evidence["contrast"]
    assert z == (-1. if c is None else c)
    h = hashlib.sha256(raw + DETAIL.pack(*record) + trace + PAIR.pack(planned,old_y)).digest()

    # Start offline diagnosis only after the actual callback and final decisions.
    probe, y = paid[254]
    x, endpoint = paid[255]
    xs = sorted(paid[:254])
    j = min(range(254),key=lambda j:xs[j][1])
    b, bottom = xs[j]
    sign = 1 if probe > b else -1
    near, high = xs[j-sign]
    far, other = xs[j+sign]
    d, q = abs(near-b),abs(probe-b)
    shift = sign*(x-probe)
    equal = high == other and d < abs(far-b)
    in_window = -1/6 <= r <= -1/6 + 14/8192
    selected = in_window and abs(z-(1/6+1/128)) <= 6/1024
    protected = any(vc < k <= pc for k in (1,2))
    item = dict(index=i,slot=s,center=p[0],response=r,contrast=c,flags=flags,
                primary_target=s in design.PRIMARY and pc<2<=vc,strict_gain=pc<2<=vc,
                response_switch=in_window,selected=selected,at_risk=protected,changed_grade=pc!=vc,
                probe=probe,parent_x=planned,vertex=x,shift=shift,equal=equal,pgap=pg,vgap=vg,
                predicted=predicted,drop=drop,probe_value=y,bottom=bottom,high=high,
                d=d,q=q,width=w,depth=depth)
    if equal:
        item.update(normalized_shift=shift/d,coordinate_error=abs(x-(probe+sign*d*displacement(r))),
                    midpoint_error=abs(probe-(near+far)/2))
        if family == 0:
            floor = y+r*(high-bottom)/2
            on_segment = sign*(p[0]-probe)>=0 and all(
                value == abs((point-p[0])/w)-depth for point,value in ((b,bottom),(probe,y),(x,endpoint)))
            item["straight_segment"] = on_segment
            if on_segment:
                t = (w*(high+depth)-q)/d
                item.update(floor=floor,endpoint_error=abs(abs(floor+depth)-(endpoint+depth)),
                            perfect_response=(t-1)/(t-.5) if t!=.5 else None)
    return h, item


def summarize(rows):
    ranges = {}
    for key in ("center","response","contrast","width","depth","d","q","shift","normalized_shift",
                "midpoint_error","coordinate_error","floor","endpoint_error","perfect_response"):
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            ranges[key] = [min(values),max(values)]
    return dict(cases=len(rows),centers=len({r["index"] for r in rows}),
                slot_counts=dict(sorted(Counter(str(r["slot"]) for r in rows).items())),
                equal=sum(r["equal"] for r in rows),
                straight_segment=sum(bool(r.get("straight_segment")) for r in rows),
                in_response_band=sum(r["response_switch"] for r in rows),
                selected=sum(r["selected"] for r in rows),ranges=ranges)


def examine(folder, params, report, workers):
    score = json.loads(report.read_text())
    panel = score["panel"]
    path = folder/(panel+".rows")
    assert sha(path) == score["stream_sha256"]["rows"]
    registry = json.loads((HERE/"results/parameters.json").read_text())
    assert sha(params) == registry["panels"][panel]["sha256"]
    jobs = []
    with params.open("rb") as f:
        for record in DETAIL.iter_unpack(path.read_bytes()):
            f.seek(record[0]*PARAM.size)
            jobs.append((f.read(PARAM.size),record))
    h = hashlib.sha256()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for digest, row in pool.map(inspect,jobs,chunksize=32):
            h.update(digest)
            rows.append(row)
    assert len(rows) == score["negative_actions"]
    targets = [r for r in rows if r["primary_target"]]
    risks = [r for r in rows if r["response_switch"] and r["at_risk"]]
    accepted = [r for r in rows if r["selected"]]
    assert len(accepted) == score["policies"]["guarded"]["all"]["changed"]
    matches = {}
    populations = ledger.populations()
    for key in design.REGIMES:
        transfer = [r for r in rows if r["slot"] in populations[key] and r["strict_gain"]]
        matches[key] = dict(targets=score["policies"]["negative"][key]["targets"],
                            actionable_strict_gains=summarize(transfer))
    return dict(panel=panel,report_sha256=sha(report),replayed=len(rows),comparison_calls=len(rows)*257,
                ordered_sha256=h.hexdigest(),negative=summarize(rows),
                primary_targets=score["policies"]["negative"]["primary"]["targets"],
                actionable_primary_targets=summarize(targets),
                response_losses=summarize(risks),selected=summarize(accepted),
                selected_grade_changes=summarize([r for r in accepted if r["changed_grade"]]),
                matched_linear=matches,primary_example=next(iter(targets),None),at_risk=risks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("params",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    write_json(a.out,examine(a.folder,a.params,a.report,a.workers))
