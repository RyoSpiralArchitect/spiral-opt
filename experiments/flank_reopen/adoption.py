"""Evaluate both independent panels against the pre-registered criteria."""
import argparse
import json
from pathlib import Path
from experiments.affine_finish.common import sha,write_json
from experiments.flank_reopen import design,selected


def decide(folder):
    decisions={}
    for panel,(size,_) in design.PANELS.items():
        path=folder/(panel+".json")
        d=json.loads(path.read_text())
        audit=json.loads((folder/(panel+"-audit.json")).read_text())
        assert d["centers"]==size and d["cases"]==60*size and d["rules"]["selected"]==selected()
        assert audit["score_sha256"]==sha(path) and audit["independent_integer_recount"]
        s=d["branches"]["selected"]
        assert s["passed"]==all(s["gates"].values())
        decisions[panel]=dict(gates=s["gates"],passed=s["passed"],score_sha256=sha(path))
    passed=all(v["passed"] for v in decisions.values())
    result=dict(rule=selected() if passed else 0,locked_rule=selected(),passed=passed,panels=decisions,
                scope="Opt-in 256-evaluation solver for the registered synthetic one-dimensional populations.")
    write_json(folder/"adoption.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path)
    print(decide(p.parse_args().folder)["rule"])
