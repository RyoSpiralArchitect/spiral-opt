"""Apply the pre-registered joint condition to the two independent panels."""
import argparse
import json
from pathlib import Path
from experiments.affine_finish.common import sha,write_json
from experiments.background_crossing import design,locked


def decide(work):
    policy=locked()
    panels={}
    for p,(n,_) in design.PANELS.items():
        path=work/(p+".json")
        s=json.loads(path.read_text());audit=json.loads((work/(p+"-audit.json")).read_text())
        assert s["centers"]==n and s["cases"]==54*n and s["rules"]["candidate"]==policy
        assert audit["score_sha256"]==sha(path) and audit["independent_integer_recount"]
        b=s["branches"][str(policy)]
        assert b["passed"]==all(b["gates"].values())
        panels[p]=dict(gates=b["gates"],passed=b["passed"],score_sha256=sha(path))
    passed=bool(policy) and all(v["passed"] for v in panels.values())
    result=dict(passed=passed,rule=policy if passed else 0,locked_candidate=policy,panels=panels,
                fallback="Previously adopted 256-call flank-reopen rule 119.")
    write_json(work/"adoption.json",result);return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path)
    print(decide(p.parse_args().work)["rule"])
