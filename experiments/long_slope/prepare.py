"""Reconstruct prior center registries, then draw the two frozen panels."""
import argparse
import json
from pathlib import Path
from experiments.affine_finish.common import sha, write_json
from experiments.inner_band import prepare as prior
from experiments.long_slope import design


def history():
    seen, manifests = prior.history()
    path = Path(prior.__file__).with_name("results") / "parameters.json"
    previous = json.loads(path.read_text())
    for name, (count, seed) in prior.design.PANELS.items():
        assert prior.plateau.draw(count, seed, seen) == previous["panels"][name]
    assert len(seen) == previous["unique_centers_including_history"] == 281085888
    manifests[prior.__name__] = sha(path)
    return seen, manifests


def draw(out, seen, manifests):
    from experiments.long_slope import lock
    lock.verify()
    before = len(seen)
    out.mkdir(parents=True, exist_ok=True)
    panels = {}
    for name, (count, seed) in design.PANELS.items():
        panels[name] = prior.plateau.draw(count, seed, seen, out / (name + ".params"))
        print(name, count, panels[name]["skipped_duplicates"], flush=True)
    write_json(out / "parameters.json", dict(historical_centers=before, unique_new_centers=len(seen)-before,
               unique_centers_including_history=len(seen), panels=panels, prior_manifests=manifests, selection_sha256=lock.DIGEST))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    draw(parser.parse_args().out, *history())
