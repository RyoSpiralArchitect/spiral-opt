"""Count where the locked crossing stops on each population's strict old-V residuals."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.affine_finish.common import write_json
from experiments.background_crossing import data, design, guards, locked


def progression(rows, features, baseline, slots, rule):
    """Count successive necessary conditions among centers where the old V beats the parent."""
    mask = np.isin(rows["slot"], slots) & (rows["parent"] < 2) & (rows["vertex"] >= 2)
    model = rows["models"][:, 0]
    linear, _, _, short_span = features.T
    stages = {"old_v_residual": sum(baseline[i]["old_v_residual"] for i in slots),
              "parent_declined_on_target_route": int(mask.sum())}
    for name, condition in (
        ("background_height_window", model["window"] <= rule.window),
        ("distinct_crossing_available", (model["actions"] & 1) != 0),
        ("six_point_model_available", linear >= 0),
        ("six_point_v_fits", linear <= guards.TOLERANCES[rule.tolerance]),
        ("two_flat_short_intervals", short_span >= 0),
        ("short_span_inside_window", (short_span >= 8.) & (short_span < 8.5)),
        ("crossing_hits_strict", (model["cats"] & 3) >= 2),
        ("crossing_hits_ultra", (model["cats"] & 3) == 3),
    ):
        mask &= condition
        stages[name] = int(mask.sum())
    assert list(stages.values()) == sorted(stages.values(), reverse=True)
    return stages


def explain(folder, reports, out):
    policy = locked()
    rule = guards.RULES[policy - (len(design.RULES) - 1)]
    assert (rule.point, rule.veto, rule.span) == (0, 0, 3)
    panels = {}
    for panel in design.PANELS:
        score = json.loads((reports / (panel + ".json")).read_text())
        assert score["rules"]["diagnostic"] == policy
        p = folder / panel
        rows = data.read(p.with_suffix(".rows"), len(design.CELLS))
        features = data.guard_values(p.with_suffix(".guards"), rows)
        record = score["branches"][str(policy)]["per_slot"]
        populations = {"primary": design.PRIMARY}
        for regime, name in enumerate(design.REGIMES):
            populations[name] = [i for i, (tick, family, _, v) in enumerate(design.CELLS)
                                 if tick == 1 and family == 0 and v == regime]
        panels[panel] = {}
        for name, slots in populations.items():
            counts = progression(rows, features, score["base_by_slot"], slots, rule)
            assert counts["crossing_hits_strict"] == sum(record[i]["recovered"] for i in slots)
            assert counts["crossing_hits_ultra"] == sum(record[i]["witness_ultra"] for i in slots)
            panels[panel][name] = counts
    write_json(out, dict(diagnostic=True, policy=policy, panels=panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("streams", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    explain(args.streams, args.reports, args.out)
