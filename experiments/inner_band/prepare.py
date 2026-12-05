"""Regenerate the full prior center registry before drawing either fresh panel."""
import argparse
import json
from pathlib import Path

from experiments.affine_finish.common import sha, write_json
from experiments.plateau_finish import prepare as plateau
from experiments.short_flank import prepare as short
from experiments.inner_band import design


def history():
    budget = plateau.budget
    seen = budget.prior.historical()
    manifests = {}
    stages = ((budget.prior, budget.prior.PANELS), (budget,budget.PANELS),
              (plateau.curvature,plateau.curvature.PANELS),
              (plateau.veto,plateau.veto.design.PANELS | plateau.veto.design.SHAPES),
              (plateau.bilateral,plateau.bilateral.design.PANELS), (plateau,plateau.design.PANELS),
              (short,short.design.PANELS))
    for module,panels in stages:
        source = Path(module.__file__).with_name("results")/"parameters.json"
        expected = json.loads(source.read_text())
        assert len(seen) == expected["historical_centers"]
        for name,(n,seed) in panels.items():
            actual = (plateau.draw(n,seed,seen) if module in (plateau.bilateral,plateau,short)
                      else budget.draw_panel(name,n,seed,seen))
            assert actual == expected["panels"][name]
        assert len(seen) == expected["unique_centers_including_history"]
        manifests[module.__name__] = sha(source)
        print("verified",module.__name__,len(seen),flush=True)
    assert len(seen) == 176228288
    return seen,manifests


def fresh(out, seen, manifests):
    from experiments.inner_band import lock
    lock.verify()
    before = len(seen)
    out.mkdir(parents=True,exist_ok=True)
    panels = {}
    for name,(n,seed) in design.PANELS.items():
        panels[name] = plateau.draw(n,seed,seen,out/(name+".params"))
        print("fresh",name,n,panels[name]["skipped_duplicates"],flush=True)
    write_json(out/"parameters.json",dict(historical_centers=before,unique_new_centers=len(seen)-before,
              unique_centers_including_history=len(seen),panels=panels,prior_manifests=manifests,selection_sha256=lock.DIGEST))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    fresh(parser.parse_args().output,*history())
