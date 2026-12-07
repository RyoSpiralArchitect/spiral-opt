"""Compare complete 256-callback paths across runtimes on the fixed first development group."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import struct

from experiments.affine_finish.common import write_json
from experiments.affine_finish.solver import PAIR
from experiments.background_crossing.design import shape
from experiments.background_crossing.reference import measured
from experiments.measured_v import design, reference, run
from experiments.three_valleys.prepare import PARAM


# Full case commitment, diagnostic coordinates, ordinates, decision, word, extra counts.
ROW = struct.Struct("<32s32s32s32s4I")
RULES = (576, 568, 575)
PANEL = "confirm-a"


def callback(raw, slot):
    p = PARAM.unpack(raw)
    tick, family, width, regime = design.CELLS[slot]
    return measured(run, 576, design.objective(p, family, width, regime), tick / 8)


def inspect_center(job):
    idx, raw = job
    center = hashlib.sha256(b"spiral-opt/measured-v/center/v1\0" + raw)
    words = []
    table = bytearray()
    totals = [0, 0, 0]
    for slot in range(len(design.CELLS)):
        blob, word, extras = reference.one(raw, idx, slot, RULES)
        actual, paid = callback(raw, slot)
        xs = b"".join(paid[j:j+8] for j in range(0, len(paid), 16))
        ys = b"".join(paid[j+8:j+16] for j in range(0, len(paid), 16))
        center.update(blob)
        words.append(word)
        table.extend(ROW.pack(hashlib.sha256(blob).digest(), hashlib.sha256(xs).digest(),
                              hashlib.sha256(ys).digest(), bytes.fromhex(actual["decision_sha256"]), word, *extras))
        totals = [a + b for a, b in zip(totals, extras)]
    return bytes(table), center.digest(), struct.pack("<54I", *words), totals


def scan(folder, params, table, out, workers):
    h = hashlib.sha256(b"spiral-opt/measured-v/group/v1\0" + PANEL.encode() + b"\0" + struct.pack("<Q", 0))
    totals = [0, 0, 0]
    with (folder / (PANEL + ".codes")).open("rb") as source, params.open("rb") as f, table.open("wb") as dest:
        jobs = [(j, f.read(PARAM.size)) for j in range(design.GROUP)]
        with ProcessPoolExecutor(workers) as pool:
            for rows, center, words, extras in pool.map(inspect_center, jobs, chunksize=4):
                assert source.read(len(words)) == words
                dest.write(rows)
                h.update(center)
                totals = [a + b for a, b in zip(totals, extras)]
    with (folder / (PANEL + ".groups")).open("rb") as f:
        original = f.read(reference.GROUP_BYTES)
    cells = design.GROUP * len(design.CELLS)
    write_json(out, dict(cases=cells, paid_callback_calls=8*256*cells, group=h.hexdigest(),
                         native_group=original[:32].hex(), all_words_match=True,
                         extra_counts_match=struct.pack("<3I", *totals) == original[32:],
                         table_sha256=hashlib.sha256(table.read_bytes()).hexdigest()))


def compare(left, right):
    a = list(ROW.iter_unpack(left.read_bytes()))
    b = list(ROW.iter_unpack(right.read_bytes()))
    assert len(a) == len(b) == design.GROUP * len(design.CELLS)
    names = ("case_commitment", "diagnostic_x", "diagnostic_y", "diagnostic_decision", "outcome_word",
             "extra_distinct_old", "extra_old", "extra_probe")
    totals = {key: sum(l[i] != r[i] for l, r in zip(a, b)) for i, key in enumerate(names)}
    samples = {}
    for label, field in (("x",1), ("y",2)):
        for i, (l, r) in enumerate(zip(a, b)):
            if l[field] != r[field]:
                center, slot = divmod(i, len(design.CELLS))
                family = design.CELLS[slot][1]
                samples.setdefault(label + str(family), [center, slot])
    return dict(differing_cases=totals, first_case_by_field_and_family=samples)


def example(params, center, slot):
    with params.open("rb") as fp:
        fp.seek(center * PARAM.size)
        raw = fp.read(PARAM.size)
    par = PARAM.unpack(raw)
    _, family, width, regime = design.CELLS[slot]
    amp, depth = shape(par[0], regime)
    _, trace = callback(raw, slot)
    values = []
    for x, y in PAIR.iter_unpack(trace):
        z = x*x
        u = (x-par[0])/width
        exponential = math.exp(-z-.04*z*z if regime == 5 else -z)
        sine = math.sin(par[5]*u) if family == 2 else 0.
        terms = (1.-amp*exponential, ((x-par[2])/par[3])**2-.4,
                 (abs(u) if family == 0 else u*u) - depth + (par[4]*sine**2 if family == 2 else 0.))
        assert min(terms) == y
        values.append(dict(x=x.hex(), y=y.hex(), component=("background","competitor","well")[terms.index(y)],
                           exponential=exponential.hex(), sine=sine.hex()))
    return values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("scan")
    for name in ("folder","params","table","out"):
        s.add_argument(name,type=Path)
    s.add_argument("--workers",type=int,default=3)
    c = sub.add_parser("compare")
    for name in ("left","right","out"):
        c.add_argument(name,type=Path)
    e = sub.add_parser("example")
    e.add_argument("params",type=Path)
    e.add_argument("center",type=int)
    e.add_argument("slot",type=int)
    e.add_argument("out",type=Path)
    a = p.parse_args()
    if a.action=="scan": scan(a.folder,a.params,a.table,a.out,a.workers)
    if a.action=="compare": write_json(a.out,compare(a.left,a.right))
    if a.action=="example": write_json(a.out,example(a.params,a.center,a.slot))
