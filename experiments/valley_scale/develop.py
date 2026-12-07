"""Calibrate and rank the preregistered branches on both previous panels."""
import argparse
import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
import numpy as np

from experiments.affine_finish.common import sha, write_json
from experiments.valley_scale import data, rules

def select(folder):
    previous = Path(__file__).resolve().parents[1]/"phase_slope/results"
    arrays = []
    for name in ("confirm-a","confirm-b"):
        a = data.rows(folder/("dev-"+name+".features"), 24)
        old = json.loads((previous/(name+".json")).read_text())
        assert len(a) == old["eligible_rows"]
        arrays.append(a)
    combined = np.concatenate(arrays)
    code,slot = combined["code"],combined["slot"]
    native,vertex = code & 3, (code >> 2) & 3
    linear = (slot % 6)//2 == 0
    positive = linear & (native < 2) & (vertex == 2)
    coarse = linear & (native < 1) & (vertex >= 1)
    probes = combined["data"][positive]
    calibration = {"slope":float(np.median(probes[:,0])),
                   "basin":float(np.median(probes[probes[:,4] != rules.MISSING_BASIN,4]))}
    panel_phase = np.concatenate([i*4+a["slot"]//6 for i,a in enumerate(arrays)])
    total = np.bincount(panel_phase[positive], minlength=8)
    assert total.tolist() == [1528,1101,1124,1114,1463,1101,1097,1129]
    ranks = []
    tested = []
    candidates = tuple(rules.candidates())
    harm = native > vertex
    for i,rule in enumerate(candidates):
        take = data.picks(rule,combined,calibration)
        recoveries = np.bincount(panel_phase[positive & take], minlength=8).tolist()
        coarse_saved = int(np.count_nonzero(coarse & take))
        losses = np.bincount(panel_phase[harm & take], minlength=8).tolist()
        count = int(take.sum())
        worst = min(Fraction(int(x),int(y)) for x,y in zip(recoveries,total))
        ranks.append((not any(losses),worst,sum(recoveries),coarse_saved,-count,-i))
        tested.append(dict(id=i,**asdict(rule),strict_saved=recoveries,coarse_saved=coarse_saved,
                           losses_either_threshold=losses,offers=count))
    def best(eligible):
        choices = [i for i,r in enumerate(candidates) if i==0 or (r.kind in eligible and ranks[i][0])]
        return max(choices,key=ranks.__getitem__)
    champions = {kind:best({kind}) for kind in rules.KINDS}
    selection = dict(calibration=calibration,primary=best(set(rules.KINDS)-{"slope"}),champions=champions,
                     eligible_strict=total.tolist(),rule_count=len(candidates),
                     source_sha256={p.name:sha(p) for p in sorted(folder.glob("dev-confirm-*.features"))},
                     frozen_order=[asdict(r) for r in candidates])
    write_json(folder/"development.json",dict(panel_order=["confirm-a","confirm-b"],phase_ticks=[0,-2,2,4],
               calibration=calibration,eligible_strict=total.tolist(),candidates=tested))
    write_json(folder/"selection.json",selection)
    return selection


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    selected=select(parser.parse_args().folder)
    print(selected["primary"],selected["champions"],selected["calibration"])
