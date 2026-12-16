"""Verify the center registry and wait for the public selection before drawing new cases."""
import argparse
import json
from pathlib import Path
from time import sleep

from experiments.affine_finish.common import sha, write_json
from experiments.turnback_v import prepare as prior
from experiments.measured_v import prepare as measured
from experiments.turnback_v import design as earlier
from experiments.offset_v import prepare as offset
from experiments.outer_v import layout as design


def prepare(out, public_lock):
    crossing = measured.crossing
    flank = crossing.flank
    valley = flank.valley
    phase = valley.previous
    seen, manifests = phase.previous.history()
    draw = phase.previous.prior.plateau.draw
    for module, panels in ((phase.previous, phase.previous.design.PANELS), (phase, valley.phase.PANELS),
                           (valley, valley.PANELS), (flank, flank.design.PANELS),
                           (crossing, crossing.design.PANELS), (measured, measured.design.PANELS),
                           (prior, earlier.PANELS), (offset, design.previous.PANELS)):
        record = Path(module.__file__).with_name("results") / "parameters.json"
        receipt = json.loads(record.read_text())
        assert len(seen) == receipt["historical_centers"]
        for p, (n, seed) in panels.items():
            assert draw(n, seed, seen) == receipt["panels"][p]
        assert len(seen) == receipt["unique_centers_including_history"]
        manifests[module.__name__] = sha(record)
        print("verified", module.__name__, len(seen), flush=True)
    before = len(seen)
    assert before == 641_271_744
    selection = Path(__file__).with_name("results") / "selection.json"
    if public_lock:
        while not public_lock.is_file():
            sleep(3)
        assert public_lock.read_text().split()[1] == sha(selection)
    assert selection.is_file()
    out.mkdir(parents=True, exist_ok=True)
    panels = {}
    for p, (n, seed) in design.PANELS.items():
        panels[p] = draw(n, seed, seen, out / (p + ".params"))
        print(p, n, len(panels[p]["skipped_duplicates"]), flush=True)
    write_json(out/"parameters.json", dict(historical_centers=before, unique_new_centers=len(seen)-before,
               unique_centers_including_history=len(seen), panels=panels, prior_manifests=manifests,
               selection_sha256=sha(selection)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--wait-for", type=Path)
    args = p.parse_args()
    prepare(args.out, args.wait_for)
