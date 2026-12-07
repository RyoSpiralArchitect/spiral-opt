"""Attribute each paired success and loss to the reserved probe or the final correction."""
import argparse
import json
from pathlib import Path

from experiments.affine_finish.common import write_json
from experiments.measured_v import design


def attribution(group, level):
    changes = group["comparisons"]
    result = changes["diagnostic_vs_parent"][level]
    control = changes["return_vs_parent"][level]
    movement = changes["diagnostic_vs_return"][level]
    # If the parent fails, the original 255th query also fails. A return-control hit
    # in that case comes from the early probe and survives either last action.
    probe_gain = control["gained"]
    correction_gain = result["gained"] - probe_gain
    # If the return control hits and the diagnostic misses, the displaced point must
    # have hit. Both branches retain the probe. The parent retained the displaced point.
    lost_displaced = movement["lost"]
    lost_even_on_return = result["lost"] - lost_displaced
    rescued_control_loss = control["lost"] - lost_even_on_return
    assert movement["gained"] == correction_gain + rescued_control_loss
    counts = dict(gained_with_probe=probe_gain, gained_only_on_correction=correction_gain,
                  lost_even_on_return=lost_even_on_return, lost_by_skipping_displaced=lost_displaced,
                  recovered_after_control_miss=rescued_control_loss)
    assert min(counts.values()) >= 0
    return counts


def summarize(folder, out):
    records = {}
    for panel in design.PANELS:
        score = json.loads((folder / (panel + ".json")).read_text())
        slots = [{k: attribution(row, k) for k in ("coarse", "strict", "ultra")} for row in score["per_slot"]]
        families = {}
        for f, name in enumerate(("linear", "quadratic", "ripple_decoy")):
            members = [r for r, cell in zip(slots, design.CELLS) if cell[1] == f]
            families[name] = {k: {field: sum(r[k][field] for r in members) for field in slots[0][k]}
                              for k in slots[0]}
        for k in slots[0]:
            assert {field: sum(f[k][field] for f in families.values()) for field in slots[0][k]} == attribution(score["all_cases"], k)
        records[panel] = dict(families=families, all_cases={k: attribution(score["all_cases"], k) for k in slots[0]},
                              primary={k: attribution(score["blocks"]["primary"], k) for k in slots[0]})
    write_json(out, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    summarize(args.folder, args.out)
