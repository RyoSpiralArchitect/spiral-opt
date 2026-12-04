"""Redraw all six predecessor panels and prove disjointness before measuring new centers."""
import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.affine_finish.common import history, write_json
from experiments.three_valleys import prepare as prior
from experiments.budget_three_valleys.design import PANELS


def draw_panel(name, n, seed, seen, path=None):
    split = "transfer" if name.startswith("affine-") else "confirm"
    digest = hashlib.sha256()
    blocks = history.draw(split, n, seed)
    stream = NamedTemporaryFile(dir=path.parent, delete=False) if path else nullcontext(None)
    temp = Path(stream.name) if path else None
    try:
        with stream as out:
            for i, block in enumerate(blocks):
                center = block["center"]
                if block["id"] != i or center in seen:
                    raise ValueError(f"duplicate or out-of-order center in {name} at {i}")
                seen.add(center)
                row = prior.PARAM.pack(*prior.parameters(block))
                digest.update(row)
                if out is not None:
                    out.write(row)
        if path:
            temp.replace(path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)
    return {"centers": n, "seed": seed, "sha256": digest.hexdigest()}


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    seen = prior.historical()
    archive = Path(prior.__file__).with_name("results")/"parameters.json"
    old = json.loads(archive.read_text())
    if len(seen) != old["historical_centers"]:
        raise ValueError("historical registry differs")
    for name, (n, seed) in prior.PANELS.items():
        if draw_panel(name, n, seed, seen) != old["panels"][name]:
            raise ValueError("previous parameter bytes differ for "+name)
    if len(seen) != old["unique_centers_including_history"]:
        raise ValueError("previous six-panel registry differs")
    historical = len(seen)
    panels = {}
    for name, (n, seed) in PANELS.items():
        panels[name] = draw_panel(name, n, seed, seen, out/(name+".params"))
        print(name, n, flush=True)
    write_json(out/"parameters.json", dict(historical_centers=historical, panels=panels,
               unique_new_centers=len(seen)-historical, unique_centers_including_history=len(seen),
               predecessor_parameters_sha256=hashlib.sha256(archive.read_bytes()).hexdigest()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
