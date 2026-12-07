"""Describe coincident V probes on the fixed primary residuals after scoring the parent path."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import flank_reopen
from experiments.affine_finish.common import write_json
from experiments.background_crossing.reference import measured
from experiments.measured_v import data, design, geometry
from experiments.three_valleys.prepare import PARAM


def primary_pairs(folder, panel, old):
    if old:
        rows = np.fromfile(folder / (panel + ".cases"), dtype=data.CHALLENGE)
        return [(int(row["center"]), int(row["slot"])) for row in rows if row["slot"] in design.PRIMARY]
    matrix = data.codes(folder / (panel + ".codes"))
    pairs = []
    for slot in design.PRIMARY:
        v = matrix[:, slot]
        eligible = (((v >> 4) & 3) < 2) & (((v >> 8) & 3) >= 2)
        pairs.extend((int(center), slot) for center in np.flatnonzero(eligible))
    return sorted(pairs)


def describe(folder, params, panel, old, out):
    records = []
    counts = Counter()
    calls = 0
    with params.open("rb") as fp:
        for center, slot in primary_pairs(folder, panel, old):
            fp.seek(center * PARAM.size)
            p = PARAM.unpack(fp.read(PARAM.size))
            tick, family, width, regime = design.CELLS[slot]
            assert family == regime == 0
            f = design.objective(p, family, width, regime)
            parent, _ = measured(flank_reopen.run, 119, f, tick / 8)
            samples = parent["observations"]
            x, y = samples[254]
            late = parent["decision"]["offer"]["vertex"]
            g = geometry.offer(samples[:254], (-16., 16.), float("nan"))
            # Only the original 255th ordinate enters either proposal.
            seen = dict(samples)
            def observe(q):
                if q not in seen:
                    seen[q] = f(q)
                return seen[q]
            best255 = min(z for _, z in samples[:255])
            assert parent["fun"] + 1 > .001 and min(best255, observe(late)) + 1 <= .001
            same = g is not None and g["probe"] == x
            row = dict(center=center, slot=slot, coincident=same, improves_prefix=y < min(z for _, z in samples[:254]),
                       parent_gap=parent["fun"] + 1, late_v_gap=min(best255, observe(late)) + 1,
                       evaluation_sha256=parent["evaluations_sha256"])
            counts["coincident"] += same
            if same:
                terminal = samples[-1][0]
                adjusted = geometry.correction(g, y, terminal)
                height = .5 * g["predicted"] + .5 * y
                row.update(mid_height_error=abs(height + 1), response=(y - g["predicted"]) / g["drop"],
                           band=adjusted["window"], available=adjusted["full_ok"],
                           full_x=adjusted["full"], old_v_x=late, original_final_x=terminal)
                row["full_gap"] = min(best255, observe(adjusted["full"])) + 1
                row["half_gap"] = min(best255, observe(adjusted["half"])) + 1
                counts["exact_mid_height_1e-12"] += abs(height + 1) <= 1e-12
                counts["available_full"] += adjusted["full_ok"]
                counts["full_strict"] += row["full_gap"] <= .001
                counts["full_ultra"] += row["full_gap"] <= 1e-8
                counts["half_strict"] += row["half_gap"] <= .001
                counts["same_full_and_late_v"] += adjusted["full"] == late
            calls += 256 + len(seen) - len(dict(samples))
            records.append(row)
    write_json(out, dict(panel=panel, historical_challenge=old, cases=len(records),
                         callback_calls_including_diagnostic=calls, counts=dict(counts), rows=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("params", type=Path)
    parser.add_argument("panel")
    parser.add_argument("out", type=Path)
    parser.add_argument("--old", action="store_true")
    args = parser.parse_args()
    describe(args.folder, args.params, args.panel, args.old, args.out)
