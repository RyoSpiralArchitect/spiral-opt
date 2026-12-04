"""Measure distinct counterfactual last calls on the published affine panel, then rank all rules."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.affine_finish import common as c, solver

HIST = c.ROOT/"experiments/gate_correction/results/transfer"
FIELDS = ("block", "family", "width", "budget", "one", "both", "radius", "parent_coarse", "parent_strict",
          "coarse_mask", "strict_mask")
FAMILIES = tuple(dict.fromkeys(f for f, _, _ in c.expected_cells("affine")))


def calibrate_cell(block, cell, reference, ledger):
    family, width, budget = cell
    objective, bounds, minimum, scale = c.make_case(block, family, width)
    parent, paid, data = c.public_parent(objective, bounds, budget)
    native, last_y = paid[-1]
    pgap = c.gap(parent["fun"], minimum, scale)
    c.require((parent["x"], parent["fun"], pgap, parent["chosen_cutoff"]) == reference, "historical parent differs")
    points = dict(paid[:-1])
    shape = solver.valley(points, bounds, budget)
    offers = solver.coordinates(shape, points, native)
    observed = {native:last_y}
    before = min(points.values())
    masks = [0, 0]
    for i, x in enumerate(offers):
        if x not in observed:
            observed[x] = objective(x)
        g = c.gap(min(before, observed[x]), minimum, scale)
        for j, (_, level) in enumerate(c.LEVELS):
            masks[j] |= int(g <= level) << i
    # This commitment covers each distinct paid calibration probe and its mapping to all nine actions.
    ledger.update(hashlib.sha256(data).digest())
    ledger.update(bytes.fromhex(parent["trace_sha256"]))
    ledger.update(solver.canonical(None if shape is None else solver.asdict(shape))+b"\0")
    for x in offers:
        ledger.update(solver.PAIR.pack(x, observed[x]))
    flags = tuple(int(pgap <= q) for _, q in c.LEVELS)
    row = None
    if any(mask != hit*((1<<len(offers))-1) for mask, hit in zip(masks, flags)):
        c.require(shape is not None, "missing geometry for a changed outcome")
        row = (block["id"], family, width, budget, shape.one, shape.both, shape.radius, *flags, *masks)
    return row, len(observed)-1, flags


def calibrate_part(folder, start, data):
    counts = Counter()
    cells = c.expected_cells("affine")
    with c.compressed(folder/"differences.csv.gz") as ds, c.compressed(folder/"development-blocks.csv.gz") as bs:
        dif, blocks = csv.writer(ds, lineterminator="\n"), csv.writer(bs, lineterminator="\n")
        if start == 0:
            dif.writerow(FIELDS)
            blocks.writerow(("block", "parent_paid", "new_probe_calls", "discordant_cases", "sha256"))
        for block, match in data:
            ledger = hashlib.sha256(b"spiral-opt/affine-finish/calibration/v1\0"+solver.canonical(block)+b"\0")
            extra = different = budget_sum = 0
            for cell, reference in zip(cells, match, strict=True):
                row, n, hits = calibrate_cell(block, cell, reference, ledger)
                if row:
                    dif.writerow(row)
                    different += 1
                extra += n
                budget_sum += cell[2]
                counts["parent_coarse"] += hits[0]
                counts["parent_strict"] += hits[1]
            blocks.writerow((block["id"], budget_sum, extra, different, ledger.hexdigest()))
            counts.update(parent_paid=budget_sum, new_probe_calls=extra, discordant_cases=different, cases=len(cells))
    return counts


def measure(raw, out, workers):
    history = json.loads((HIST/"summary.json").read_text())
    c.require(c.sha(raw) == history["raw_sha256"] and c.sha(HIST/"blocks.json.gz") == history["blocks_sha256"],
              "wrong historical raw cases or block parameters")
    blocks = c.read_json_gz(HIST/"blocks.json.gz")["affine"]
    config = dict(stage="development", blocks=len(blocks), sources=c.source_hashes(c.SOURCES),
                  input_sha256=c.sha(raw), input_blocks_sha256=c.sha(HIST/"blocks.json.gz"))
    cells = c.expected_cells("affine")
    with c.stage(out, config) as identity:
        data = []
        with gzip.open(raw, "rt", newline="") as stream:
            rows = csv.DictReader(stream)
            for block in blocks:
                match = []
                for f,w,b in cells:
                    row = next(rows)
                    c.require((int(row["block"]), row["family"], float(row["width"]), int(row["budget"])) ==
                              (block["id"], f, w, b), "historical row order differs")
                    k = row["candidate_cutoff"]
                    match.append((float(row["t"+k+"_x"]), float(row["t"+k+"_fun"]), float(row["candidate_gap"]), int(k)))
                data.append((block, match))
            c.require(next(rows, None) is None, "extra training row")
        parts = c.run_shards(calibrate_part, out, identity, data, (), workers)
        counts = sum((Counter(p["counts"]) for p in parts), Counter())
        c.require(counts["cases"] == history["matched_cases"] and counts["parent_paid"] == 384*counts["cases"] and
                  counts["parent_strict"] == history["hits"]["candidate"]["strict"] and
                  counts["parent_coarse"] == history["hits"]["candidate"]["primary"], "training population differs")
        files = {name:c.concatenate(out, parts, name) for name in ("differences.csv.gz", "development-blocks.csv.gz")}
        c.write_json(out/"summary.json", dict(**config, **counts, workers=workers, shards=len(parts), files=files))
        print(counts, flush=True)


def rank(folder):
    with gzip.open(folder/"differences.csv.gz", "rt", newline="") as source:
        rows = [(FAMILIES.index(r["family"]), int(r["block"])%4, float(r["one"]), float(r["both"]), float(r["radius"]),
                 int(r["parent_coarse"]), int(r["parent_strict"]), int(r["coarse_mask"]), int(r["strict_mask"]))
                for r in csv.DictReader(source)]
    table = []
    for name, rule in solver.RULES.items():
        coarse, strict = [0]*4, [0]*4
        if rule.action >= 0:
            bit = 1 << rule.action
            for f, fold, one, both, rad, pc, ps, cm, sm in rows:
                if ((rule.radius is None or rad <= rule.radius) and
                    (rule.flanks == "none" or (one if rule.flanks == "one" else both) >= rule.threshold)):
                    coarse[f] += bool(cm & bit)-pc
                    strict[fold] += bool(sm & bit)-ps
        guards = int(rule.radius is not None) + int(rule.flanks != "none")
        key = (max(0, -min(coarse)), -min(strict), -sum(strict), -sum(coarse), guards, name)
        table.append((key, coarse, strict))
    return sorted(table)


def fit(folder):
    summary = json.loads((folder/"summary.json").read_text())
    c.require(all(c.sha(folder/p) == digest for p, digest in summary["files"].items()), "development receipt changed")
    table = rank(folder)
    with c.compressed(folder/"ranking.csv.gz") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("rank", "rule", "coarse_shortfall", *FAMILIES, *(f"strict_fold{i}" for i in range(4))))
        for i, (key, coarse, strict) in enumerate(table,1):
            writer.writerow((i, key[-1], key[0], *coarse, *strict))
    key, coarse, strict = table[0]
    selection = dict(winner=key[-1], parameters=solver.asdict(solver.RULES[key[-1]]), candidates=len(table),
                     coarse_family_deltas=coarse, strict_fold_deltas=strict, families=FAMILIES,
                     training_summary_sha256=c.sha(folder/"summary.json"), ranking_sha256=c.sha(folder/"ranking.csv.gz"),
                     sources=c.source_hashes(c.SOURCES))
    c.write_json(folder/"selection.json", selection)
    print(key[-1], coarse, strict, c.sha(folder/"selection.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    a = sub.add_parser("measure")
    a.add_argument("raw", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--workers", type=int, default=12)
    b = sub.add_parser("fit")
    b.add_argument("output", type=Path)
    args = p.parse_args()
    if args.op == "measure":
        measure(args.raw, args.output, args.workers)
    else:
        fit(args.output)
