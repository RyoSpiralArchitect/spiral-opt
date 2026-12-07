"""Replay residual cases to diagnose the predicted V depth after scoring."""
import argparse
from pathlib import Path

import numpy as np

from experiments import valley_scale
from experiments.affine_finish.common import write_json
from experiments.flank_reopen import data, design, run, selected
from experiments.three_valleys.prepare import PARAM
from experiments.valley_scale import rules, shoulder


def inspect(folder, params, panel):
    rows = data.read_rows(folder / (panel + ".rows"))
    residual = ((rows["code"] & 3) < 2) & (((rows["code"] >> 2) & 3) == 2)
    missed = rows[residual & np.isin(rows["slot"], design.PRIMARY) & ~data.choose(design.RULES[selected()], rows)]
    examples = []
    tol = design.TOLERANCES[0]
    with params.open("rb") as stream:
        for row in missed:
            center, slot = int(row["center"]), int(row["slot"])
            stream.seek(center * PARAM.size)
            tick, family, width, depth, background = design.CELLS[slot]
            fun = design.previous.objective(PARAM.unpack(stream.read(PARAM.size)), family, width, depth, background)
            parent = run("selected", fun, (-16, 16), phase=tick/8, capture=True)
            v = valley_scale.run("v", fun, (-16, 16), phase=tick/8, capture=True)
            paid = parent["observations"][:-1]
            assert len(paid) == 255 and paid == v["observations"][:-1]
            assert not parent["decision"]["use_v"] and parent["fun"]+1 > .001 and v["fun"]+1 <= .001
            points = dict(paid)
            vertex, measured = v["observations"][-1]
            assert vertex == parent["decision"]["offer"]["vertex"]
            _, predicted = rules.features(points, vertex)
            original = min(shoulder.features(points, predicted)[::6])
            measured_error = min(shoulder.features(points, measured)[::6])
            known_minimum_error = min(shoulder.features(points, -1.)[::6])
            assert original > tol
            examples.append(dict(center=center, slot=slot, predicted_apex=predicted, measured_at_vertex=measured,
                                 signed_height_error=predicted-measured, original_peak_error=original,
                                 measured_height_peak_error=measured_error, known_minimum_peak_error=known_minimum_error,
                                 parent_gap=parent["fun"]+1,
                                 v_gap=v["fun"]+1,trace_sha256=parent["trace_sha256"]))
    errors = [e["signed_height_error"] for e in examples]
    return dict(cases=len(examples), extra_callback_calls=len(examples)*512,
                measured_height_supported=sum(e["measured_height_peak_error"] <= tol for e in examples),
                known_minimum_supported=sum(e["known_minimum_peak_error"] <= tol for e in examples),
                signed_height_error_range=[min(errors), max(errors)] if errors else [],
                examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("streams", type=Path)
    parser.add_argument("parameters", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, {p: inspect(args.streams, args.parameters / (p+".params"), p) for p in design.PANELS})
