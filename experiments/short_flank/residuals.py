"""Explain each fresh strict linear opportunity left after the incumbent's plateau rule."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path

from experiments.affine_finish.common import gap, write_json
from experiments.short_flank import design, geometry, lock, run_locked
from experiments.short_flank.replay import STRIDE
from experiments.three_valleys.prepare import PARAM, unpack_block
from experiments.three_valleys.replay import recorded

REASONS = (*geometry.STATUS[:4], "short_already_reached", "short_missing", "short_below_target",
           "short_not_flat", "rescued")


def jobs(path):
    mark = bytes(int(b & 240 == 112 and b & 3 < 2 and (b >> 2) & 3 == 2) for b in range(256))
    start = 0
    with path.open("rb") as stream:
        while block := stream.read(2048 * STRIDE):
            for pos in range(0, len(block), STRIDE):
                plateau = int.from_bytes(block[pos+384:pos+432], "little")
                marks = block[pos:pos+384].translate(mark)
                k = marks.find(b"\1")
                while k != -1:
                    row, col = divmod(k, 6)
                    if col < 2 and not (plateau >> k) & 1:
                        yield start + row, col, block[pos+432+k]
                    k = marks.find(b"\1", k+1)
                start += 64


def update_range(ranges, key, low, high):
    old = ranges.get(key, (low, high))
    ranges[key] = (min(low, old[0]), max(high, old[1]))


def batch(data, panel, ids):
    assert (lock.RULE.depth, lock.RULE.mode, lock.RULE.units, lock.RULE.guard) == (2, "exact", "half", "none")
    totals, descriptors = Counter(), Counter()
    ranges, first = {}, {}
    with (data/(panel+".params")).open("rb") as stream:
        for idx, col, stored_depth in ids:
            stream.seek(idx * PARAM.size)
            block = unpack_block(PARAM.unpack(stream.read(PARAM.size)), "familiar")
            family, width, budget = design.CELLS[col]
            objective, bounds, minimum, scale = design.objective(block, family, width)
            result, raw = recorded(run_locked, objective, bounds, budget)
            decision = result["decision"]
            offer = decision["final_offer"]
            assert len(raw) == 16*budget and offer["veto_requested"] and not offer["bilateral_protected"] and not offer["plateau_protected"]
            profile = offer["short_flank_profile"]
            assert offer["short_flank_depth"] == stored_depth
            reason = geometry.STATUS[profile["status"]]
            if reason == "eligible":
                span, slope, _, _ = profile["runs"][lock.RULE.depth-1]
                if profile["short_span"] >= lock.RULE.reach:
                    reason = "short_already_reached"
                elif span < 0:
                    reason = "short_missing"
                elif span < lock.RULE.reach:
                    reason = "short_below_target"
                elif slope > lock.RULE.tolerance:
                    reason = "short_not_flat"
                else:
                    reason = "rescued"
                for key, value in (("fixed_long_span",profile["long_span"]), ("initial_short_span",profile["short_span"]),
                                   ("extended_short_span",span), ("extended_maximum_slope",slope)):
                    if value >= 0:
                        update_range(ranges, key, value, value)
                descriptors["eligible"] += 1
                descriptors["complete_exactly_flat_extended_short"] += int(slope == 0)
                for reach in (6.5, 7., 10.):
                    descriptors[f"flat_crosses_{reach:g}_half_widths"] += int(slope == 0 and profile["short_span"] < reach <= span)
            won = gap(result["fun"], minimum, scale) <= .001
            assert (reason == "rescued") == bool(stored_depth) == won
            totals[reason] += 1
            if reason not in first:
                first[reason] = dict(center=idx, cell=col, panel=panel, width=width, long_side=profile["long_side"],
                                     long_span=profile["long_span"], initial_short_span=profile["short_span"],
                                     extended_short=profile["runs"][1] if profile["status"] == 4 else None,
                                     paid_prefix_sha256=decision["prefix_sha256"])
    return totals, descriptors, ranges, first


def run(data, workers):
    records = {}
    for panel in design.PANELS:
        counts = json.loads((data/(panel+".json")).read_text())["groups"]["linear_well"]["strict"]
        ids = list(jobs(data/(panel+".bin")))
        assert len(ids) == counts["remaining_before"]
        totals, desc = Counter(), Counter()
        ranges, first = {}, {}
        chunks = [ids[i:i+192] for i in range(0, len(ids), 192)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for ct, geom, limits, examples in pool.map(batch, repeat(data), repeat(panel), chunks):
                totals.update(ct)
                desc.update(geom)
                for key, (low, high) in limits.items():
                    update_range(ranges, key, low, high)
                for key, example in examples.items():
                    first.setdefault(key, example)
        assert sum(totals.values()) == len(ids) and totals["rescued"] == counts["additional_recovered"]
        records[panel] = dict(cases=len(ids), public_calls=256*len(ids), reasons={k:totals[k] for k in REASONS},
                              eligible_descriptors=dict(sorted(desc.items())), eligible_ranges=ranges, first_example_by_reason=first)
        print(panel,records[panel]["reasons"],flush=True)
    write_json(data/"residuals.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run(args.data, args.workers)
