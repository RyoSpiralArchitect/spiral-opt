"""Verify previous registries, then generate both new disjoint parameter streams."""
import argparse
import json
from pathlib import Path
from experiments.affine_finish.common import sha,write_json
from experiments.plateau_finish import prepare as prior
from experiments.short_flank import design,lock


def prepare(out):
    lock.verify()
    out.mkdir(parents=True,exist_ok=True)
    budget=prior.budget
    seen=budget.prior.historical()
    manifests={}
    earlier=((budget.prior,budget.prior.PANELS),(budget,budget.PANELS),(prior.curvature,prior.curvature.PANELS),
             (prior.veto,prior.veto.design.PANELS|prior.veto.design.SHAPES),(prior.bilateral,prior.bilateral.design.PANELS),
             (prior,prior.design.PANELS))
    for module,panels in earlier:
        path=Path(module.__file__).with_name("results")/"parameters.json"
        saved=json.loads(path.read_text())
        assert saved["historical_centers"]==len(seen)
        for name,(n,seed) in panels.items():
            actual=(prior.draw(n,seed,seen) if module in (prior.bilateral,prior) else budget.draw_panel(name,n,seed,seen))
            assert actual==saved["panels"][name]
        assert len(seen)==saved["unique_centers_including_history"]
        manifests[module.__name__]=sha(path)
    before=len(seen)
    assert before==92342208
    panels={}
    for name,(n,seed) in design.PANELS.items():
        panels[name]=prior.draw(n,seed,seen,out/(name+".params"))
        print(name,n,panels[name]["skipped_duplicates"],flush=True)
    write_json(out/"parameters.json",dict(historical_centers=before,unique_new_centers=len(seen)-before,
               unique_centers_including_history=len(seen),prior_manifests=manifests,selection_sha256=lock.SELECTION_SHA256,panels=panels))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    prepare(p.parse_args().data)
