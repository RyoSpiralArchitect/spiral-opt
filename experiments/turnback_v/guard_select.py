"""Verify the frozen window's changed grades, then screen the prespecified contrast guards."""
import argparse
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path

from experiments import flank_reopen
from experiments.affine_finish.common import sha, write_json
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.three_valleys.prepare import PARAM
from experiments.turnback_v import HERE, contrast, design, develop, evidence, ledger


def recover(old, dev, panel):
    path = dev / (panel+".rows")
    report = json.loads((HERE/"results"/(panel+"-development.json")).read_text())
    assert sha(path) == report["rows_sha256"]
    params = old/(panel+".params")
    expected = json.loads((HERE.parent/"measured_v/results/parameters.json").read_text())
    assert sha(params) == expected["panels"][panel]["sha256"]
    rows = []
    with params.open("rb") as fp:
        for row in ledger.ROW.iter_unpack(path.read_bytes()):
            i,s,pc,vc,flags,response,*_ = row
            if not design.use(contrast.BASE,response,flags):
                continue
            fp.seek(i*PARAM.size)
            p = PARAM.unpack(fp.read(PARAM.size))
            tick,f,w,r = design.CELLS[s]
            fn = design.objective(p,f,w,r)
            parent,_ = measured(flank_reopen.run,119,fn,tick/8)
            paid = parent["observations"]
            g = evidence(paid[:255],(-16.,16.),parent["decision"],paid[255][0])
            vy = fn(parent["decision"]["offer"]["vertex"])
            depth = shape(p[0],r)[1]
            vgap = min(vy,min(y for _,y in paid[:255]))+depth
            assert ledger.record(i,s,pc,vc,g,parent["fun"]+depth,vgap) == ledger.ROW.pack(*row)
            assert ledger.grade(vgap)==vc and ledger.grade(parent["fun"]+depth)==pc
            rows.append(dict(center=i, slot=s, parent=pc, vertex=vc, flags=flags, response=response,
                             contrast=contrast.value(paid), trace_sha256=parent["evaluations_sha256"]))
    write_json(dev/(panel+"-contrast.json"), rows)


def choose(folder,out):
    base = json.loads((HERE/"results/selection.json").read_text())
    assert base["diagnostic"] == contrast.BASE and not base["candidate"]
    inputs = {p:json.loads((folder/(p+"-contrast.json")).read_text()) for p in design.PANELS}
    target = {}
    for panel, rows in inputs.items():
        stats = base["record"]["panels"][panel]
        assert len(rows) == stats["grade_changes"]
        target[panel] = stats["primary_targets"]
    records = []
    for idx, guard in enumerate(contrast.GUARDS, contrast.FIRST):
        scores = {}
        for panel, rows in inputs.items():
            kept = [(r["slot"],r["parent"],r["vertex"],r["flags"],r["response"])
                    for r in rows if guard.accepts(r["contrast"])]
            scores[panel] = develop.statistics(kept,contrast.BASE,target[panel])
        records.append(dict(id=idx,guard=asdict(guard),panels=scores))

    def loss(r):
        return sum(d["coarse_lost"]+d["strict_lost"] for d in r["panels"].values())

    def ranking(r):
        panels = list(r["panels"].values())
        return (min(Fraction(d["primary_recovered"],d["primary_targets"]) for d in panels),
                -r["guard"]["j"],sum(d["linear_strict_gained"] for d in panels),
                -abs(r["guard"]["k"]),-r["id"])

    cover = [r for r in records if ranking(r)[0] >= Fraction(9,10)]
    eligible = [r for r in cover if loss(r) == 0]
    winner = max(eligible,key=ranking) if eligible else max(cover or records,key=lambda r:(-loss(r),*ranking(r)))
    out.mkdir(exist_ok=True,parents=True)
    write_json(out/"guard-development.json",dict(guards=records,inputs={
        p:sha(folder/(p+"-contrast.json")) for p in inputs}))
    selection = dict(candidate=winner["id"] if eligible else 0,diagnostic=winner["id"],base=contrast.BASE,
                     eligible=len(eligible),meets_recovery=len(cover),record=winner,
                     first_selection_sha256=sha(HERE/"results/selection.json"),
                     guard_development_sha256=sha(out/"guard-development.json"))
    write_json(out/"guard-selection.json",selection)
    print(selection,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dev",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--previous",type=Path)
    args=p.parse_args()
    if args.previous:
        for panel in design.PANELS:
            recover(args.previous,args.dev,panel)
    choose(args.dev,args.out)
