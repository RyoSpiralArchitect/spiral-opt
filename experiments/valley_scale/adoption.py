"""Apply the registered gates to the locked integrated policy and all earlier generations."""
import argparse
import json
from pathlib import Path
from experiments.affine_finish.common import sha,write_json

def decide(folder):
    panels=("confirm-a","confirm-b","challenge-a","challenge-b")
    reports={p:json.loads((folder/(p+"-extended.json")).read_text()) for p in panels}
    for panel in panels:
        audit=json.loads((folder/(panel+"-audit.json")).read_text())
        assert audit["source_scores_sha256"]==sha(folder/(panel+"-extended.json"))
    generations={}
    for mode in ("selected","anchor","shoulder","integrated"):
        gates={p:{k:v["gates"][mode]["passed"] for k,v in r["blocks"].items()} for p,r in reports.items()}
        primary=all(ok for p in panels[:2] for k,ok in gates[p].items() if k!="known+2")
        challenge=all(gates[p]["deformed+1"] for p in panels[2:])
        generations[mode]=dict(gates=gates,new_grids_and_competitor=primary,deformed_background=challenge,
                               passed=primary and challenge)
    result=dict(policy="integrated" if generations["integrated"]["passed"] else "exterior",
        scope="Opt-in 256-evaluation optimizer on the registered synthetic one-dimensional populations.",
        generations=generations,scores_sha256={p:sha(folder/(p+"-extended.json")) for p in panels})
    write_json(folder/"adoption.json",result)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path)
    print(decide(p.parse_args().folder)["policy"])
