"""Independent public-callback replay and ordered block commitment verification."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import tempfile

from experiments import affine_finish, flank_height, gate_correction, three_valleys
from experiments.affine_finish import common
from experiments.terminal_sweep import solver as terminal
from experiments.three_valleys import design, prepare

PAIR = struct.Struct(">dd")
TAG = b"spiral-opt/three-valleys/block/v1\0"


def recorded(entry, objective, bounds, budget):
    paid = []
    def pay(x):
        y = objective(x)
        paid.append((x, y))
        return y
    result = entry(pay, bounds, budget)
    assert len(paid) == len({x for x, _ in paid}) == result["physical"] == result["logical"] == budget
    assert result["cache_hits"] == 0 and min(paid, key=lambda p:p[1]) == (result["x"], result["fun"])
    raw = b"".join(PAIR.pack(*p) for p in paid)
    assert hashlib.sha256(raw).hexdigest() == result["evaluations_sha256"]
    return result, raw


def replay_case(block, cell):
    family, width, budget = cell
    obj, bounds, minimum, scale = design.make_case(block, family, width)
    t2, t2raw = recorded(lambda *args: terminal.run_rule("t2-vertex", *args), obj, bounds, budget)
    t4, t4raw = recorded(lambda *args: terminal.run_rule("t4-vertex", *args), obj, bounds, budget)
    p, praw = recorded(gate_correction.run_locked, obj, bounds, budget)
    v, vraw = recorded(affine_finish.run_locked, obj, bounds, budget)
    h, hraw = recorded(flank_height.run_locked, obj, bounds, budget)
    g, graw = recorded(three_valleys.run_locked, obj, bounds, budget)
    assert t2raw[:-64] == t4raw[:-64]
    k = p["chosen_cutoff"]
    assert k in (2, 4) and praw == (t4raw if k == 4 else t2raw)
    assert praw[:-16] == vraw[:-16] == hraw[:-16] == graw[:-16]
    assert all(arm["chosen_cutoff"] == k for arm in (v, h, g))
    shape = h["decision"]["valley"]
    hvote = bool(shape and ((shape["edge_height"] <= .97 and shape["outer_strength"] <= .75)
                            or (shape["radius"] >= .45 and shape["across"] >= .8)))
    count = g["decision"]["valley"]["valleys"] if shape else 0
    gvote = hvote or count >= 3
    assert hraw == (vraw if hvote else praw) and graw == (vraw if gvote else praw)
    distinct = praw[-16:] != vraw[-16:]
    def category(r):
        gap = common.gap(r["fun"], minimum, scale)
        return (gap <= .01) + (gap <= .001)
    flags = (category(t2) | category(t4)<<2 | category(v)<<4 | int(k==4)<<6 |
             hvote<<7 | gvote<<8 | distinct<<9)
    code = struct.pack("<HB", flags, count)
    return code, t2raw + t4raw[-64:] + vraw[-16:] + code


def one(job):
    data, name, i, single_witness = job
    domain = name.split("-")[0]
    cells = design.cells(domain)
    stride = 3*len(cells)+32
    with (data/(name+".params")).open("rb") as f:
        f.seek(i*prepare.PARAM.size)
        p = f.read(prepare.PARAM.size)
    with (data/(name+".bin")).open("rb") as f:
        f.seek(i*stride)
        expected = f.read(stride)
    block = prepare.unpack_block(prepare.PARAM.unpack(p), domain)
    ledger = bytearray(TAG + domain.encode() + b"\0" + struct.pack("<Q", i) + p)
    for j, cell in enumerate(cells):
        code, history = replay_case(block, cell)
        if expected[3*j:3*j+3] != code:
            raise ValueError(f"{name} block {i} {cell}: expected {expected[3*j:3*j+3].hex()} Python {code.hex()}")
        ledger.extend(history)
    if single_witness:
        Path(single_witness).write_bytes(ledger)
    if hashlib.sha256(ledger).digest() != expected[-32:]:
        raise ValueError(f"{name} block {i}: ordered evaluation and decision digest differs")
    return len(cells)


def verify(data, out, workers):
    with (data/"audit-blocks.json").open() as f:
        panels = json.load(f)
    result = {}
    for name, ids in panels.items():
        jobs = [(data, name, i, None) for i in ids]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cases = sum(pool.map(one, jobs, chunksize=5))
        result[name] = dict(blocks=len(ids), cases=cases, public_arm_runs=6*cases,
                            block_list_sha256=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest())
        print(name, len(ids), cases, flush=True)
    common.write_json(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--write", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--one", nargs=2, metavar=("PANEL","ID"))
    parser.add_argument("--witness")
    args = parser.parse_args()
    if args.one:
        print(one((args.data, args.one[0], int(args.one[1]), args.witness)))
    elif args.write:
        verify(args.data, args.write, args.workers)
    else:
        parser.error("use --one or --write")
