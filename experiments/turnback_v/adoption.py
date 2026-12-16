"""Apply the precommitted all-panel decision without ranking on fresh data."""
import argparse
import json
from pathlib import Path

from experiments.affine_finish.common import sha, write_json
from experiments.turnback_v import HERE, contrast, design, ledger
from experiments.turnback_v.score import gates


def decide(folder):
    lock = HERE/"results/guard-selection.json"
    frozen = json.loads(lock.read_text())
    rule = frozen["diagnostic"]
    assert rule == frozen["record"]["id"] and frozen["base"] == contrast.BASE
    dev = frozen["record"]["panels"]
    valid = frozen["candidate"] == rule and all(
        dev[p]["primary_targets"] > 0 and 10*dev[p]["primary_recovered"] >= 9*dev[p]["primary_targets"]
        and not (dev[p]["strict_lost"] or dev[p]["coarse_lost"]) for p in design.PANELS)
    panels = {}
    for p,(n,_) in design.PANELS.items():
        path = folder/(p+".json")
        report = json.loads(path.read_text())
        assert (report["panel"],report["centers"],report["cases"]) == (p,n,n*ledger.SLOTS)
        assert report["selection_sha256"] == sha(lock) and report["diagnostic"] == rule
        results = report["policies"]["guarded"]
        main, total = results["primary"],results["all"]
        checks = gates(main,total)
        assert checks == report["gates"]
        assert main["cases"] == n*len(design.PRIMARY) and total["cases"] == n*ledger.SLOTS
        for level,_ in ledger.LEVELS:
            for field in ("parent","hits","gained","lost","net"):
                assert total[level][field] == sum(s["guarded"][level][field] for s in report["per_slot"])
        panels[p] = dict(score_sha256=sha(path),gates=checks,targets=main["targets"],
                         recovered=main["strict"]["gained"],primary_strict=main["strict"],
                         all_coarse=total["coarse"],all_strict=total["strict"],all_ultra=total["ultra"])
    passed = valid and all(all(record["gates"].values()) for record in panels.values())
    return dict(rule=rule if passed else 0, parent_flank_rule=119, budget=256, diagnostic=rule,
                selection_sha256=sha(lock),development_passed=valid,adopted=passed,panels=panels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    decision = decide(a.folder)
    write_json(a.out, decision)
    print("adopted",decision["rule"])
