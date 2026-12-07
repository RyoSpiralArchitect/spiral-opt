"""Reconcile all public parameter manifests before drawing the new independent centers."""
import argparse
import json
import time
from pathlib import Path
from experiments.affine_finish.common import sha, write_json
from experiments.valley_scale import prepare as valley
from experiments.flank_reopen import design


def prepare(out, wait_for=None):
    older = valley.previous
    seen, manifests = older.previous.history()
    draw = older.previous.prior.plateau.draw
    for mod, panels in ((older.previous, older.previous.design.PANELS), (older, valley.phase.PANELS), (valley, valley.PANELS)):
        path = Path(mod.__file__).with_name("results") / "parameters.json"
        receipt = json.loads(path.read_text())
        assert len(seen) == receipt["historical_centers"]
        for name,(count,seed) in panels.items():
            assert draw(count,seed,seen) == receipt["panels"][name]
        assert len(seen) == receipt["unique_centers_including_history"]
        manifests[mod.__name__] = sha(path)
    before = len(seen)
    assert before == 494_471_104
    lock = Path(__file__).with_name("results") / "selection.json"
    if wait_for is not None:
        print("History verified; waiting for public selection.", flush=True)
        while not wait_for.is_file():
            time.sleep(3)
        assert wait_for.read_text().split()[1] == sha(lock)
    assert lock.is_file()
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for name,(count,seed) in design.PANELS.items():
        result[name] = draw(count,seed,seen,out/(name+".params"))
        print(name,count,len(result[name]["skipped_duplicates"]),flush=True)
    write_json(out/"parameters.json", dict(historical_centers=before,unique_new_centers=len(seen)-before,
               unique_centers_including_history=len(seen),panels=result,prior_manifests=manifests,selection_sha256=sha(lock)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--wait-for",type=Path)
    options=parser.parse_args()
    prepare(options.out,options.wait_for)
