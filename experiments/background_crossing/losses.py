"""Replay each protected hit lost by the locked candidate and locate its last query."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.affine_finish.common import write_json
from experiments.background_crossing import data, design, locked
from experiments.background_crossing.reference import verify_case
from experiments.three_valleys.prepare import PARAM


def replay(folder, work, out):
    candidate = locked()
    result = {}
    for panel in design.PANELS:
        path = folder / panel
        rows = data.read(path.with_suffix(".rows"), len(design.CELLS))
        features = data.guard_values(path.with_suffix(".guards"), rows)
        chosen, _ = data.choose_id(rows, features, candidate)
        old = rows["parent"]
        lost = ((old >= 1) & (chosen < 1)) | ((old >= 2) & (chosen < 2))
        examples = []
        with (work / (panel + ".params")).open("rb") as parameters:
            for i in np.flatnonzero(lost):
                r = rows[i]
                center, slot = int(r["center"]), int(r["slot"])
                parameters.seek(center * PARAM.size)
                _, row, guard, item = verify_case(parameters.read(PARAM.size), center, slot)
                assert (row, guard) == (r.tobytes(), features[i].tobytes())
                tick, family, width, regime = design.CELLS[slot]
                gaps = (item["parent_gap"], item["crossing_gap"])
                item.update(phase=tick/8, family=("linear", "quadratic", "ripple_decoy")[family],
                            width=width, population=design.REGIMES[regime],
                            strict_lost=gaps[0] <= .001 < gaps[1], coarse_lost=gaps[0] <= .01 < gaps[1])
                assert item["strict_lost"] or item["coarse_lost"]
                examples.append(item)
        score = json.loads((work / (panel + ".json")).read_text())
        cells = score["branches"][str(candidate)]["per_slot"]
        for key in ("strict_lost", "coarse_lost"):
            assert sum(e[key] for e in examples) == sum(c[key] for c in cells)
        result[panel] = dict(cases=len(examples), public_callback_runs=4*len(examples),
                             four_solver_calls=1024*len(examples), examples=examples)
    write_json(out, dict(candidate=candidate, panels=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("streams", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.streams, args.work, args.out)
