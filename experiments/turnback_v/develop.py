"""Apply the registered ranking to the complete set of potentially changed historical grades."""
import argparse
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path

from experiments.affine_finish.common import sha, write_json
from experiments.measured_v import HERE as PREVIOUS
from experiments.turnback_v import design, ledger


def statistics(rows, rule, targets):
    counts = dict(primary_recovered=0, primary_targets=targets, linear_strict_gained=0, linear_coarse_gained=0,
                  coarse_lost=0, strict_lost=0, grade_changes=0)
    for slot, pc, vc, flags, response in rows:
        if not design.use(rule, response, flags):
            continue
        counts["grade_changes"] += 1
        counts["coarse_lost"] += int(vc < 1 <= pc)
        counts["strict_lost"] += int(vc < 2 <= pc)
        if design.CELLS[slot][1] == 0:
            counts["linear_coarse_gained"] += int(pc < 1 <= vc)
            counts["linear_strict_gained"] += int(pc < 2 <= vc)
            counts["primary_recovered"] += int(slot in design.PRIMARY and pc < 2 <= vc)
    return counts


def select(records):
    def recovery(r):
        return min(Fraction(q["primary_recovered"], q["primary_targets"]) if q["primary_targets"] else Fraction(0)
                   for q in r["panels"].values())

    def loss(r):
        return sum(q["coarse_lost"] + q["strict_lost"] for q in r["panels"].values())

    def rank(r):
        w = design.WINDOWS[r["id"]]
        return (recovery(r), sum(q["linear_strict_gained"] for q in r["panels"].values()),
                sum(q["linear_coarse_gained"] for q in r["panels"].values()),
                -w.left-w.right, -abs(w.left-w.right), -w.shape, -r["id"])

    candidates = records[2:]
    cover = [r for r in candidates if recovery(r) >= Fraction(9,10)]
    eligible = [r for r in cover if loss(r) == 0]
    winner = max(eligible, key=rank)["id"] if eligible else 0
    chosen = winner or max(cover or candidates, key=lambda r:(-loss(r), *rank(r)))["id"]
    return dict(candidate=winner, diagnostic=chosen, window=asdict(design.WINDOWS[chosen]),
                windows=len(candidates), meets_recovery=len(cover),
                lossless=sum(loss(r)==0 for r in candidates), eligible=len(eligible),
                record=records[chosen], unrestricted=records[1])


def develop(folder, out):
    inputs, counts, digests = {}, {}, {}
    for panel in design.PANELS:
        report = folder/(panel+"-development.json")
        info = json.loads(report.read_text())
        ref = json.loads((PREVIOUS/"results"/(panel+".json")).read_text())
        assert info["codes_sha256"] == ref["stream_sha256"]["codes"]
        counts[panel] = ref["blocks"]["primary"]["residual"]
        path = folder/(panel+".rows")
        assert sha(path) == info["rows_sha256"]
        digests[panel] = sha(report)
        rows = list(ledger.ROW.iter_unpack(path.read_bytes()))
        assert len(rows) == info["actionable_grade_changes"]
        inputs[panel] = [(s,p,v,f,z) for _,s,p,v,f,z,*_ in rows]
    records = [dict(id=i, panels={p:statistics(rows,i,counts[p]) for p,rows in inputs.items()})
               for i in range(len(design.WINDOWS))]
    out.mkdir(exist_ok=True,parents=True)
    write_json(out/"development.json",dict(input_sha256=digests, policies=records))
    decision = select(records)
    decision["development_sha256"] = sha(out/"development.json")
    write_json(out/"selection.json",decision)
    print(decision,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    develop(args.folder,args.out)
