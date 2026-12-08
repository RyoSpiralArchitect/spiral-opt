"""Replay every changed historical control to expose its observed response and paired gaps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from experiments import flank_reopen
from experiments.affine_finish.common import write_json
from experiments.background_crossing.design import shape
from experiments.measured_v import coincident_control as control
from experiments.measured_v import design, geometry
from experiments.three_valleys.prepare import PARAM


def replay(job):
    center, raw, slots = job
    p = PARAM.unpack(raw)
    rows = []
    for slot in slots:
        tick, family, width, regime = design.CELLS[slot]
        f = design.objective(p, family, width, regime)
        parent = flank_reopen.run(119, f, (-16., 16.), phase=tick/8, capture=True)
        paid = parent["observations"]
        prefix, obs = paid[:254], paid[254]
        last, _ = control.choose(prefix, obs, parent["decision"]["offer"], paid[255][0])
        if last == paid[255][0]:
            continue
        g = geometry.offer(prefix, (-16., 16.), float("nan"))
        assert g["probe"] == obs[0]
        depth = shape(p[0],regime)[1]
        y = f(last)
        rows.append(dict(center=center,slot=slot,family=control.FAMILIES[family],
                         response=(obs[1]-g["predicted"])/g["drop"],
                         observed_mask=g["mask"],slope_balance_band=g["balance"],
                         probe_x=obs[0],probe_y=obs[1],predicted_y=g["predicted"],
                         parent_x=paid[255][0],parent_y=paid[255][1],alternative_x=last,alternative_y=y,
                         parent_gap=parent["fun"]+depth,alternative_gap=min(min(v for _,v in paid[:255]),y)+depth,
                         parent_evaluations_sha256=parent["evaluations_sha256"]))
    return rows


def collect(previous, panel, report, out, workers):
    summary = json.loads(report.read_text())
    slots = [i for i,r in enumerate(summary["per_slot"]) if r["changed"]]
    with (previous/(panel+".params")).open("rb") as f:
        f.seek(control.FIRST * PARAM.size)
        jobs = [(i, f.read(PARAM.size), slots) for i in range(control.FIRST,control.FIRST+control.SIZE)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for batch in pool.map(replay,jobs,chunksize=64) for r in batch]
    assert len(rows)==summary["all_cases"]["changed"]
    for slot in slots:
        group = [r for r in rows if r["slot"]==slot]
        expect = summary["per_slot"][slot]
        assert len(group)==expect["changed"]
        for name,t in (("coarse",.01),("strict",.001)):
            assert sum(r["alternative_gap"]<=t<r["parent_gap"] for r in group)==expect[name+"_gained"]
            assert sum(r["parent_gap"]<=t<r["alternative_gap"] for r in group)==expect[name+"_lost"]
    write_json(out, dict(panel=panel, historical_controls=True, replayed_cases=len(jobs)*len(slots),
                         comparison_calls=len(jobs)*len(slots)*256+len(rows), changed_rows=rows))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous",type=Path)
    parser.add_argument("panel",choices=tuple(design.PANELS))
    parser.add_argument("report",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    a=parser.parse_args()
    collect(a.previous,a.panel,a.report,a.out,a.workers)
