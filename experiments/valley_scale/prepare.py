"""Rebuild the historical registry and draw entirely new paired centers after the lock."""
import argparse
import json
from pathlib import Path
from experiments.affine_finish.common import sha, write_json
from experiments.phase_slope import prepare as previous, design as phase
from experiments.valley_scale.design import PANELS


def prepare(out):
    lock = Path(__file__).with_name("results") / "selection.json"
    assert lock.is_file()
    seen, manifests = previous.previous.history()
    draw = previous.previous.prior.plateau.draw
    for module, panels in ((previous.previous, previous.previous.design.PANELS), (previous, phase.PANELS)):
        path = Path(module.__file__).with_name("results") / "parameters.json"
        receipt = json.loads(path.read_text())
        assert len(seen) == receipt["historical_centers"]
        for name, (count, seed) in panels.items():
            assert draw(count, seed, seen) == receipt["panels"][name]
        assert len(seen) == receipt["unique_centers_including_history"]
        manifests[module.__name__] = sha(path)
    before = len(seen)
    assert before == 477_693_888
    out.mkdir(parents=True, exist_ok=True)
    panels = {}
    for name, (n, seed) in PANELS.items():
        panels[name] = draw(n, seed, seen, out / (name+".params"))
        print(name, n, panels[name]["skipped_duplicates"], flush=True)
    write_json(out/"parameters.json", dict(historical_centers=before, unique_new_centers=len(seen)-before,
               unique_centers_including_history=len(seen), panels=panels, prior_manifests=manifests,
               selection_sha256=sha(lock)))

if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("out", type=Path)
    prepare(args.parse_args().out)
