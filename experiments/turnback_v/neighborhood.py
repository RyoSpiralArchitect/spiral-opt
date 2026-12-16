"""Tabulate the symmetric development sweep and distinct cases behind gross losses."""
import argparse
import json
from pathlib import Path

from experiments.affine_finish.common import write_json
from experiments.turnback_v import HERE, design, ledger, contrast


def study():
    folder = HERE/"results"
    records = json.loads((folder/"development.json").read_text())["policies"]
    symmetric = []
    for i,w in enumerate(design.WINDOWS):
        if not w or w.shape or w.left != w.right:
            continue
        r = records[i]
        assert r["id"] == i
        totals = {k:sum(v[k] for v in r["panels"].values()) for k in r["panels"]["confirm-a"]}
        symmetric.append(dict(radius_units=w.left,id=i,**totals))
    panels = {}
    locked = json.loads((folder/"guard-selection.json").read_text())
    for p in design.PANELS:
        entries = json.loads((folder/(p+"-contrast.json")).read_text())
        kept = [v for v in entries if contrast.accepts(locked["diagnostic"],v["response"],v["flags"],v["contrast"])]
        targets = [v for v in entries if v["slot"] in design.PRIMARY and v["parent"]<2<=v["vertex"]]
        losses = [v for v in entries if any(v["vertex"]<k<=v["parent"] for k in (1,2))]
        assert len(entries) == len({(v["center"],v["slot"]) for v in entries})
        def totals(rows):
            return {key:dict(gained=sum(v["parent"]<k<=v["vertex"] for v in rows),
                             lost=sum(v["vertex"]<k<=v["parent"] for v in rows)) for key,k in ledger.LEVELS}
        def diagnostic(rows):
            return dict(cases=len(rows),centers=len({v["center"] for v in rows}),
                        flags=sorted({v["flags"] for v in rows}),
                        ranges={k:[min(v[k] for v in rows),max(v[k] for v in rows)] for k in ("response","contrast")})
        panels[p] = dict(response=totals(entries),guarded=totals(kept),targets=diagnostic(targets),
                         protected_losses_under_response=diagnostic(losses))
    return dict(units=8192,center=design.TARGET,pooled_equal_reach_no_shape=symmetric,panels=panels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    write_json(p.parse_args().out,study())
