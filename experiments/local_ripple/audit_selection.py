"""Independently rescore the published development table using numeric arrays."""
import argparse
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.affine_finish.common import write_json
from experiments.local_ripple import geometry
from experiments.local_ripple.prepare import verify_selection


def rows(path):
    with gzip.open(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def check(folder):
    verify_selection()
    receipt = json.loads((folder / "selection.json").read_text())
    features = rows(folder / "features.csv.gz")
    published = rows(folder / "scores.csv.gz")
    panels = list(receipt["panels"])
    codes = np.array([panels.index(row["campaign"] + "/" + row["panel"]) for row in features])
    strict, coarse = (np.array([int(row[t]) for row in features]) for t in ("strict", "coarse"))
    columns = {f"{key}@{r:g}": np.array([float(row[f"{key}@{r:g}"]) for row in features])
               for r in geometry.RADII for key in geometry.METRICS}
    grid = geometry.rule_table()
    if set(grid) != {row["rule"] for row in published} or len(grid) != len(published):
        raise ValueError("candidate set differs")
    ranks = []
    eligible = 0
    for row in published:
        rule_id = row["rule"]
        radius, terms = grid[rule_id]
        selected = np.logical_or.reduce([columns[f"{key}@{radius:g}"] >= t for key, t in terms])
        panels_used = codes[selected]

        def sums(values):
            return np.bincount(panels_used, weights=values[selected], minlength=len(panels)).astype(int)

        values = zip(sums(strict), sums(coarse), sums(strict < 0), sums(coarse < 0), strict=True)
        missed = other_losses = strict_total = coarse_total = 0
        recoveries = []
        for panel, (sn, cn, sl, cl) in zip(panels, values, strict=True):
            expected = [int(row[panel + "/" + key]) for key in
                        ("strict_net", "coarse_net", "strict_lost", "coarse_lost")]
            if expected != [sn, cn, sl, cl]:
                raise ValueError(f"paired counts differ for {rule_id}/{panel}")
            if "/familiar-" in panel:
                available = int(strict[codes == panels.index(panel)].sum())
                assert available == receipt["panels"][panel]["available_256_strict"]
                recoveries.append(Fraction(int(sn), available))
                strict_total += int(sn)
                coarse_total += int(cn)
                cases_256 = receipt["panels"][panel]["cases"] // 2
                missed += int(sn <= 0) + int(10000 * cn <= -cases_256)
            else:
                other_losses += int(sl + cl)
                missed += int(sl > 0) + int(cl > 0)
        eligibility_and_totals = (missed, other_losses, str(min(recoveries)), strict_total, coarse_total)
        assert eligibility_and_totals == (int(row["missed_conditions"]), int(row["smooth_affine_losses"]),
                    row["worst_familiar_recovery"], int(row["familiar_strict"]), int(row["familiar_coarse"]))
        eligible += int(missed == 0)
        ranks.append((missed, other_losses, -min(recoveries), -strict_total, -coarse_total, len(terms), radius,
                      tuple(geometry.METRICS.index(key) for key, _ in terms), tuple(-t for _, t in terms), rule_id))
    if ranks != sorted(ranks) or ranks[0][-1] != receipt["winner"] or eligible != receipt["eligible_rules"]:
        raise ValueError("winner, eligibility or rank order differs")
    return dict(cases=receipt["historical_cases"], disagreements=len(features), panels=len(panels),
                rules=len(ranks), eligible=eligible, winner=ranks[0][-1], verified_order_and_counts=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, check(Path(__file__).with_name("results") / "training"))
