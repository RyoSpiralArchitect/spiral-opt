"""Rank every signed magnitude window against the locked exterior parent."""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from experiments.affine_finish.common import compressed, sha, write_json
from experiments.long_slope import design, geometry as g, records

GROUPS = tuple((f,p) for f in design.FAMILIES for p in design.PANELS)
COUNTS = ("strict_saved", "strict_lost", "coarse_saved", "coarse_lost")
WIDTH = len(GROUPS) * len(COUNTS)


def prefix_tables(panels):
    edges = np.asarray(g.EDGES)
    result = {}
    for direction in g.DIRECTIONS:
        table = np.zeros((len(edges), WIDTH + 1), dtype=np.int64)
        for panel_idx, a in enumerate(panels):
            ratio = a["ratio"]
            keep = np.ones(len(a), dtype=bool)
            if direction == "rise": keep = ratio > 0.
            if direction == "fall": keep = ratio < 0.
            bins = np.searchsorted(edges, np.abs(ratio), side="left")
            native = a["code"] & 3
            v = (a["code"] >> 2) & 3
            def counts(mask):
                return np.bincount(bins[keep & mask], minlength=len(edges))
            for family in range(3):
                group = a["cell"] // 2 == family
                for level_idx, k in enumerate((2, 1)):
                    ix = (2 * family + panel_idx) * 4 + 2 * level_idx
                    table[:, ix] = counts(group & (v >= k) & (native < k))
                    table[:, ix+1] = counts(group & (native >= k) & (v < k))
            table[:, -1] += counts(((native >= 1) & (v < 1)) | ((native >= 2) & (v < 2)))
        result[direction] = table.cumsum(axis=0)
    return result


def rank_key(rule, counts, expanded_loss, denominators):
    worst = min(counts[0]*denominators[1], counts[4]*denominators[0])
    directions = ("either", "rise", "fall", "parent")
    return (bool(expanded_loss or any(counts[1::2])), -worst, -counts[0]-counts[4],
            -counts[2]-counts[6], -sum(counts[8::4]), -sum(counts[10::4]),
            rule != g.PARENT, rule.low != 0, rule.direction not in ("parent","either"),
            rule.low-rule.high, directions.index(rule.direction), rule.low, rule.high)


def train(folder, destination):
    destination.mkdir(parents=True, exist_ok=True)
    inputs = [records.check_development(folder,p) for p in design.PANELS]
    panels, denominators = zip(*inputs)
    tables = prefix_tables(panels)
    zero = (0,) * WIDTH
    ranked = [(rank_key(g.PARENT, zero, 0, denominators), g.PARENT, zero, 0)]
    last = len(g.EDGES)-1
    for direction, table in tables.items():
        for low in range(last):
            for high in range(low+1, last+1):
                rule = g.Rule(direction, low, high)
                counts = tuple((table[high,:-1]-table[low,:-1]).tolist())
                loss = int(table[min(last,high+1),-1]-table[max(0,low-1),-1])
                ranked.append((rank_key(rule,counts,loss,denominators), rule, counts, loss))
    ranked.sort(key=lambda item:item[0])
    scores = "scores.csv.gz"
    with TemporaryDirectory(dir=destination) as tmp:
        path = Path(tmp)/scores
        with compressed(path) as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["direction","low","high","qualified","expanded_loss_cases",
                             *(f"{f}/{p}/{c}" for f,p in GROUPS for c in COUNTS)])
            for key, rule, counts, loss in ranked:
                writer.writerow([rule.direction,rule.low,rule.high,int(not key[0]),loss,*counts])
        path.replace(destination/scores)
    chosen = {}
    for role, candidates in (("window",ranked),("cap",[r for r in ranked if r[1].low == 0])):
        key, rule, counts, loss = candidates[0]
        chosen[role] = dict(rule=asdict(rule), candidates=len(candidates),
            qualified=sum(not r[0][0] for r in candidates), expanded_losses=loss,
            effects={f+"/"+p:dict(zip(COUNTS,counts[i*4:i*4+4])) for i,(f,p) in enumerate(GROUPS)})
    source = Path(__file__).parent
    evidence = {p:{suffix:sha(folder/(p+suffix)) for suffix in (".slopes",".ext")} for p in design.PANELS}
    write_json(destination/"selection.json", dict(selected=chosen, residuals=list(denominators),
         slope_rows=[len(a) for a in panels], scores_sha256=sha(destination/scores), evidence_sha256=evidence,
         sources_sha256={f:sha(source/f) for f in ("PROTOCOL.md","geometry.py","design.py","records.py","census.cpp","training.py")}))
    for role, choice in chosen.items():
        print(role, choice, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    train(args.data, args.destination)
