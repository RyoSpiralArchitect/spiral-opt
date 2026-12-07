"""Verify all earlier draws and require the recorded selection before making new draws."""
import argparse
import json
from pathlib import Path
import time

from experiments.affine_finish.common import sha, write_json
from experiments.flank_reopen import prepare as flank
from experiments.background_crossing import design


def prepare(out, marker=None):
    valley = flank.valley
    phase = valley.previous
    seen, manifests = phase.previous.history()
    draw = phase.previous.prior.plateau.draw
    for module, panels in ((phase.previous, phase.previous.design.PANELS),
                           (phase, valley.phase.PANELS), (valley, valley.PANELS), (flank, flank.design.PANELS)):
        path = Path(module.__file__).with_name("results") / "parameters.json"
        receipt = json.loads(path.read_text())
        assert len(seen) == receipt["historical_centers"]
        for name, (n, seed) in panels.items():
            assert draw(n, seed, seen) == receipt["panels"][name]
        assert len(seen) == receipt["unique_centers_including_history"]
        manifests[module.__name__] = sha(path)
    before = len(seen)
    assert before == 515_442_624
    lock = Path(__file__).with_name("results") / "selection.json"
    guarded=lock.with_name("guard-selection.json")
    if marker:
        print("Registry verified; waiting for public lock", flush=True)
        while not marker.exists():
            time.sleep(3)
        assert marker.read_text().split()[1:3] == [sha(lock),sha(guarded)]
    assert lock.is_file() and guarded.is_file()
    out.mkdir(exist_ok=True, parents=True)
    panels = {}
    for p, (count, seed) in design.PANELS.items():
        panels[p] = draw(count, seed, seen, out / (p + ".params"))
        print(p, count, len(panels[p]["skipped_duplicates"]), flush=True)
    write_json(out/"parameters.json", dict(historical_centers=before, unique_new_centers=len(seen)-before,
               unique_centers_including_history=len(seen), panels=panels, prior_manifests=manifests,
               selection_sha256=sha(lock)))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("out", type=Path)
    args.add_argument("--wait-for", type=Path)
    o = args.parse_args()
    prepare(o.out, o.wait_for)
