"""Locate primary targets in the original coordinate system, independent of policy selection."""
import argparse
from pathlib import Path
import json

from experiments.affine_finish.common import sha, write_json
from experiments.three_valleys.prepare import PARAM
from experiments.turnback_v import HERE, design
from experiments.turnback_v.score import DETAIL

# Descriptive locations observed on A, recorded before reading the completed panel B.
A_COORDINATES = {6:-13.2026,12:-13.1163,18:-13.0776}


def footprint(params, folder, report):
    result = json.loads(report.read_text())
    panel = result["panel"]
    source = folder/(panel+".rows")
    assert result["stream_sha256"]["rows"] == sha(source)
    draws = json.loads((HERE/"results/parameters.json").read_text())
    assert sha(params) == draws["panels"][panel]["sha256"]
    records = {s:[] for s in design.PRIMARY}
    with params.open("rb") as f:
        for i,s,p,v,flags,r,pred,drop,pg,vg,z in DETAIL.iter_unpack(source.read_bytes()):
            if s in records and p < 2 <= v:
                f.seek(i*PARAM.size)
                x = PARAM.unpack(f.read(PARAM.size))[0]
                records[s].append(x)
    slots = []
    for s,xx in records.items():
        tick,_,w,_ = design.CELLS[s]
        expected = A_COORDINATES.get(s)
        slots.append(dict(slot=s,tick=tick,width=w,targets=result["per_slot"][s]["guarded"]["targets"],
                          actionable=len(xx),minimum=min(xx) if xx else None,maximum=max(xx) if xx else None,
                          a_location=expected,matches_to_four_decimals=sum(round(x,4)==expected for x in xx)))
    total = sum(slot["targets"] for slot in slots)
    actionable = sum(slot["actionable"] for slot in slots)
    assert total == result["policies"]["negative"]["primary"]["targets"]
    assert actionable == result["policies"]["negative"]["primary"]["strict"]["gained"]
    return dict(panel=panel,report_sha256=sha(report),targets=total,actionable_targets=actionable,
                matches_to_four_decimals=sum(slot["matches_to_four_decimals"] for slot in slots),slots=slots)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("params",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    write_json(a.out,footprint(a.params,a.folder,a.report))
