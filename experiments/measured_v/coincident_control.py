"""Test one observed negative-response rule on an unselected historical control interval."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct

from experiments import flank_reopen
from experiments.affine_finish.common import sha, write_json
from experiments.affine_finish.solver import PAIR
from experiments.background_crossing import HERE as PREVIOUS
from experiments.background_crossing.design import shape
from experiments.measured_v import design, geometry
from experiments.three_valleys.prepare import PARAM


FIRST = 1_048_576
SIZE = 4_096
CHUNK = 16
TOTALS = ("cases", "coincident", "improved_below_prediction", "qualified", "changed",
          "coarse_gained", "coarse_lost", "strict_gained", "strict_lost")
FAMILIES = ("linear", "quadratic", "ripple_decoy")


def choose(prefix, probe, old_offer, parent_last):
    # The y value at the parent's final query is intentionally absent from these inputs.
    g = geometry.offer(prefix, (-16., 16.), float("nan"))
    match = g is not None and g["probe"] == probe[0]
    below = match and probe[1] < g["y"] and probe[1] < g["predicted"]
    use = below and old_offer["curvature"]
    return (old_offer["vertex"] if use else parent_last), (bool(match), bool(below), bool(use))


def chunk(job):
    start, block = job
    counts = [[0] * len(TOTALS) for _ in design.CELLS]
    h = hashlib.sha256(b"spiral-opt/measured-v/historical-controls/v1\0" + struct.pack("<I", start))
    for raw in (block[i:i+PARAM.size] for i in range(0, len(block), PARAM.size)):
        h.update(raw)
        p = PARAM.unpack(raw)
        for slot, (tick, family, width, regime) in enumerate(design.CELLS):
            f = design.objective(p, family, width, regime)
            parent = flank_reopen.run(119, f, (-16., 16.), phase=tick/8, capture=True)
            paid = parent["observations"]
            assert len(paid) == parent["physical"] == parent["logical"] == 256
            x, flags = choose(paid[:254], paid[254], parent["decision"]["offer"], paid[255][0])
            changed = x != paid[255][0]
            y = f(x) if changed else paid[255][1]
            depth = shape(p[0], regime)[1]
            baseline = parent["fun"] + depth
            new = min(min(v for _, v in paid[:255]), y) + depth
            levels = []
            for tol in (.01, .001):
                levels.extend((new <= tol < baseline, baseline <= tol < new))
            row = (1, *flags, changed, *levels)
            for j, value in enumerate(row):
                counts[slot][j] += int(value)
            h.update(bytes.fromhex(parent["evaluations_sha256"]) + bytes((*flags, changed)) + PAIR.pack(x, y))
    return counts, h.digest()


def report(old, panel, out, workers):
    path = old/(panel+".params")
    previous = json.loads((PREVIOUS/"results/parameters.json").read_text())["panels"][panel]
    assert sha(path) == previous["sha256"]
    values = [[0] * len(TOTALS) for _ in design.CELLS]
    h = hashlib.sha256(b"spiral-opt/measured-v/historical-control-panel/v1\0" + panel.encode() + b"\0")
    with path.open("rb") as f:
        f.seek(FIRST * PARAM.size)
        block = f.read(SIZE * PARAM.size)
    assert len(block) == SIZE * PARAM.size
    jobs = [(FIRST+i, block[i*PARAM.size:(i+CHUNK)*PARAM.size]) for i in range(0,SIZE,CHUNK)]
    with ProcessPoolExecutor(workers) as pool:
        for counts, digest in pool.map(chunk,jobs,chunksize=2):
            h.update(digest)
            for sums, row in zip(values, counts):
                for j, n in enumerate(row):
                    sums[j] += n
    def total(slots):
        return {key:sum(values[i][k] for i in slots) for k,key in enumerate(TOTALS)}
    all_cases = total(range(len(design.CELLS)))
    assert all_cases["cases"] == SIZE * len(design.CELLS)
    result = dict(panel=panel, historical=True, first_center=FIRST, centers=SIZE, budget=256,
                  source_parameter_sha256=previous["sha256"], sample_parameter_sha256=hashlib.sha256(block).hexdigest(),
                  ordered_trace_sha256=h.hexdigest(), all_cases=all_cases, primary=total(design.PRIMARY),
                  families={name:total([j for j,c in enumerate(design.CELLS) if c[1]==k]) for k,name in enumerate(FAMILIES)},
                  per_slot=[dict(zip(TOTALS,row)) for row in values],
                  shared_comparison_calls=all_cases["cases"]*256+all_cases["changed"])
    write_json(out,result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path)
    p.add_argument("panel",choices=tuple(design.PANELS))
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    report(a.previous,a.panel,a.out,a.workers)
