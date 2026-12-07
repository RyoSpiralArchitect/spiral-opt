"""Apply the preregistered development and independent-confirmation gates."""
import argparse
import json
from pathlib import Path
from experiments.affine_finish.common import sha, write_json
from experiments.measured_v import HERE, design


def decide(folder, out):
    selection=json.loads((HERE/"results/selection.json").read_text())
    panels={}
    for p,(n,_) in design.PANELS.items():
        score=folder/(p+".json");s=json.loads(score.read_text())
        audit=json.loads((folder/(p+"-audit.json")).read_text())
        assert audit["independent_integer_recount"] and audit["score_sha256"]==sha(score)
        assert s["diagnostic"]==selection["diagnostic"] and s["centers"]==n and s["cases"]==54*n
        assert s["confirmation_passed"]==all(s["gates"].values())
        panels[p]=dict(passed=s["confirmation_passed"],gates=s["gates"],score_sha256=sha(score))
    passed=bool(selection["candidate"]) and all(a["passed"] for a in panels.values())
    write_json(out,dict(passed=passed,rule=selection["candidate"] if passed else 0,
                development_passed=bool(selection["candidate"]),frozen_diagnostic=selection["diagnostic"],
                panels=panels,fallback="Previously adopted flank-reopen rule 119 at 256 evaluations."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();decide(a.folder,a.out)
