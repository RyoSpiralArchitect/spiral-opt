"""Whole-block persistence and binary receipts shared by the calibration and fresh panels."""
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from experiments.allocation_sweep.study import compressed, gap, sha
from experiments.gate_correction import study as history
from experiments.gate_sweep.verify import expected_cells
from experiments.refinement_sweep.cases import make_case
from . import solver

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).with_name("results")
CHUNK = 512
SOURCES = (*history.SOURCES, "experiments/affine_finish/solver.py", "experiments/affine_finish/common.py",
           "experiments/affine_finish/develop.py")
LEVELS = (("coarse", .01), ("strict", .001))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False)+"\n"
    temp = path.with_suffix(".pending")
    temp.write_text(data)
    os.replace(temp, path)


@contextmanager
def stage(out, config):
    out.mkdir(parents=True, exist_ok=True)
    with (out/".run.lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (out/"summary.json").exists(), "completed output directory")
        marker = out/"config.json"
        if marker.exists():
            require(json.loads(marker.read_text()) == config, "cannot resume with different inputs")
        else:
            require(not (out/"parts").exists(), "unidentified partial output")
            write_json(marker, config)
        (out/"parts").mkdir(exist_ok=True)
        yield solver.sha(solver.canonical(config))


def one_shard(job):
    worker, out, identity, start, data, args = job
    final = out/"parts"/f"{start:07d}"
    if final.exists():
        r = json.loads((final/"receipt.json").read_text())
        require((r["identity"], r["first"], r["blocks"]) == (identity, start, len(data)) and
                all(sha(final/name) == digest for name, digest in r["files"].items()), "invalid completed shard")
        return r
    with tempfile.TemporaryDirectory(dir=out/"parts") as temp:
        part = Path(temp)/"finished"
        part.mkdir()
        counts = worker(part, start, data, *args)
        receipt = dict(first=start, identity=identity, blocks=len(data), counts=counts,
                       files={p.name:sha(p) for p in sorted(part.iterdir())})
        write_json(part/"receipt.json", receipt)
        os.rename(part, final)
    return receipt


def run_shards(worker, out, identity, data, args, workers):
    require(workers > 0, "expected positive worker count")
    starts = range(0, len(data), CHUNK)
    jobs = [(worker, out, identity, i, data[i:i+CHUNK], args) for i in starts]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one_shard, job) for job in jobs]
        parts = []
        for i, done in enumerate(as_completed(futures), 1):
            parts.append(done.result())
            if i % max(1, len(jobs)//8) == 0:
                print(f"{out.name} {i}/{len(jobs)} shards", flush=True)
    return sorted(parts, key=lambda item: item["first"])


def concatenate(out, parts, name):
    path = out/name
    temp = out/(name+".pending")
    with temp.open("wb") as dst:
        for part in parts:
            with (out/"parts"/f"{part['first']:07d}"/name).open("rb") as src:
                shutil.copyfileobj(src, dst)
    os.replace(temp, path)
    return sha(path)


def source_hashes(paths):
    return {p:sha(ROOT/p) for p in paths}


def read_json_gz(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def public_parent(fun, bounds, budget):
    paid = []
    def counted(x):
        y = float(fun(x))
        paid.append((x, y))
        return y
    result = solver.parent.run_locked(counted, bounds, budget)
    data = b"".join(solver.PAIR.pack(*xy) for xy in paid)
    require(len(paid) == budget == result["logical"] == result["physical"] and result["cache_hits"] == 0 and
            min(paid, key=lambda t:t[1]) == (result["x"], result["fun"]) and
            solver.sha(data) == result["evaluations_sha256"], "invalid parent history or solution")
    return result, paid, data
