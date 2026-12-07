"""Rebuild the complete published center registry, then draw the locked fresh panels."""
import argparse
import json
from pathlib import Path
from experiments.affine_finish.common import sha, write_json
from experiments.long_slope import prepare as previous
from experiments.phase_slope.design import PANELS

def prepare(out):
    seen, manifests = previous.history()
    source = Path(previous.__file__).with_name("results") / "parameters.json"
    expected = json.loads(source.read_text())
    draw = previous.prior.plateau.draw
    for name, (count, seed) in previous.design.PANELS.items():
        assert draw(count, seed, seen) == expected["panels"][name]
    before = len(seen)
    assert before == expected["unique_centers_including_history"] == 412_157_888
    manifests[previous.__name__] = sha(source)
    out.mkdir(parents=True, exist_ok=True)
    panels = {}
    for name, (count, seed) in PANELS.items():
        panels[name] = draw(count, seed, seen, out/(name+".params"))
        print(name, count, panels[name]["skipped_duplicates"], flush=True)
    write_json(out/"parameters.json", dict(historical_centers=before, unique_new_centers=len(seen)-before,
               unique_centers_including_history=len(seen), panels=panels, prior_manifests=manifests))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
