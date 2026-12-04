"""Regenerate historical seeds and verify center disjointness before writing confirmation data."""
import argparse
import json
from pathlib import Path

from experiments.affine_finish.common import sha, write_json
from experiments.budget_three_valleys import prepare as budget
from experiments.local_ripple import prepare as curvature
from experiments.veto_finish import design, lock


def prepare(out):
    lock.verify()
    out.mkdir(parents=True, exist_ok=True)
    seen = budget.prior.historical()
    previous = {}
    for module in (budget.prior, budget, curvature):
        archive = Path(module.__file__).with_name("results") / "parameters.json"
        saved = json.loads(archive.read_text())
        assert len(seen) == saved["historical_centers"]
        for name, (n, seed) in module.PANELS.items():
            assert budget.draw_panel(name, n, seed, seen) == saved["panels"][name]
        assert len(seen) == saved["unique_centers_including_history"]
        previous[archive.parents[1].name] = sha(archive)
    before = len(seen)
    assert before == 14714816
    panels = {}
    for name, (n,seed) in (design.PANELS | design.SHAPES).items():
        panels[name] = budget.draw_panel(name,n,seed,seen,out/(name+".params"))
        print(name,n,flush=True)
    write_json(out/"parameters.json", dict(historical_centers=before, unique_new_centers=len(seen)-before,
               unique_centers_including_history=len(seen), selection_sha256=lock.SELECTION_SHA256,
               previous_parameter_manifests=previous, panels=panels))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    prepare(p.parse_args().output)
