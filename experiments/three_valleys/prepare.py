"""Regenerate the parameter bytes and prove no center was previously used."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from experiments.affine_finish import common as common
from experiments.flank_gate import verify as slopes
from experiments.flank_height import study as height
from experiments.three_valleys.design import PANELS

PARAM = struct.Struct("<13d")


def parameters(b):
    return (b["center"], b["narrow_side"], b["decoy_center"], b["decoy_scale"],
            b["ripple_weight"], b["ripple_frequency"], b["smooth_frequencies"][1],
            b.get("edge_offset", 0.0), b.get("chirp_rate", 0.0), b.get("coordinate_shift", 0.0),
            b.get("coordinate_scale", 1.0), b.get("value_shift", 0.0), b.get("value_scale", 1.0))


def unpack_block(row, domain):
    center, sign, decoy, scale, a, k, mid, edge, rate, shift, stretch, offset, gain = row
    return dict(split="transfer" if domain == "affine" else "confirm", center=center,
                narrow_side=int(sign), decoy_center=decoy, decoy_scale=scale, ripple_weight=a,
                ripple_frequency=k, smooth_frequencies=[0.0, mid, 0.0], edge_offset=edge,
                chirp_rate=rate, coordinate_shift=shift, coordinate_scale=stretch,
                value_shift=offset, value_scale=gain)


def historical():
    seen = slopes.known_centers()
    for folder, stages in ((height.slopes.RESULTS, height.slopes.SPEC), (height.RESULTS, height.SPEC)):
        for name, (split, domain, n, seed) in stages.items():
            slopes.old.prior_check.reconcile_blocks(folder/name/"blocks.json.gz", split, domain, n, seed, seen)
    if len(seen) != 1869760:
        raise ValueError("historical registry mismatch")
    return seen


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    seen = historical()
    report = dict(historical_centers=len(seen), panels={})
    for name, (n, seed) in PANELS.items():
        domain = name.split("-")[0]
        digest = hashlib.sha256()
        blocks = common.history.draw("transfer" if domain == "affine" else "confirm", n, seed)
        path = out/(name+".params")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            for i, block in enumerate(blocks):
                x = block["center"]
                if x in seen or i != block["id"]:
                    raise ValueError(f"reused or out-of-order center in {name} at {i}")
                seen.add(x)
                buf = PARAM.pack(*parameters(block))
                stream.write(buf)
                digest.update(buf)
        del blocks
        tmp.replace(path)
        report["panels"][name] = dict(centers=n, seed=seed, sha256=digest.hexdigest())
        print(name, n, flush=True)
    report["unique_new_centers"] = sum(n for n, seed in PANELS.values())
    report["unique_centers_including_history"] = len(seen)
    common.write_json(out/"parameters.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
