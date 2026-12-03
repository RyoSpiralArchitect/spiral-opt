"""Run one fixed split. Each task block stays together in the output stream."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
for key in THREADS:
    os.environ[key] = "1"

import numpy
import scipy
from panel import BOUNDS, BUDGETS, FAMILIES, TRANSFER_CELLS, WIDTHS, make_blocks, make_objective
from routes import ROUTES, SCOUT_PERCENT, run_route

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIZES = {"dev": 128, "holdout": 256, "transfer": 128}
CONTROLS = ("compact", "scout50", "grid", "bracket1_12")
SEEDS = (17, 41)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def execute_block(job):
    params, names = job
    split = params["split"]
    cells = TRANSFER_CELLS if split == "transfer" else itertools.product(FAMILIES, WIDTHS)
    rows = []
    for family, width in cells:
        objective = make_objective(params, family, width)
        for budget, name in itertools.product(BUDGETS, names):
            seeds = SEEDS if name == "compact" or name in SCOUT_PERCENT else (None,)
            for seed in seeds:
                row = dict(split=split, block=params["id"], family=family, width=width,
                           budget=budget, route=name, seed=seed)
                calls = 0
                observed = math.inf
                def counted(x):
                    nonlocal calls, observed
                    if not BOUNDS[0] <= x <= BOUNDS[1] or calls >= budget:
                        raise ValueError("budget or bounds violation")
                    calls += 1
                    value = objective(x)
                    observed = min(observed, value)
                    return value
                try:
                    result = run_route(name, counted, BOUNDS, budget, seed)
                    if not (0 < calls == result["physical"] <= result["logical"] <= budget
                            and calls + result["cache_hits"] == result["logical"]
                            and math.isfinite(observed) and observed >= -1
                            and result["fun"] == observed == objective(result["x"])):
                        raise ValueError("independent best-value or accounting check failed")
                    row.update(result)
                except Exception as exc:
                    row.update(error=f"{type(exc).__name__}: {exc}", observed_calls=calls)
                rows.append(row)
    return rows


def run(args):
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if args.split == "dev":
        if args.selection:
            raise ValueError("dev does not accept a selection")
        names = ROUTES
    else:
        if args.selection is None:
            raise ValueError("supply the frozen development selection")
        selection = json.loads(args.selection.read_text())
        winner = selection["winner"]
        if winner not in ROUTES or selection["split"] != "dev":
            raise ValueError("invalid development selection")
        names = tuple(dict.fromkeys((winner, *CONTROLS)))

    output = args.output
    meta = output.with_name(output.name + ".meta.json")
    if output.exists() or meta.exists():
        raise FileExistsError("use a new output path")
    partial = output.with_name(output.name + ".partial")
    blocks = make_blocks(args.split, SIZES[args.split])
    start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    n_rows = n_errors = 0
    with partial.open("xb") as binary:
        with gzip.GzipFile(filename="", fileobj=binary, mode="wb", mtime=0, compresslevel=3) as stream:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for index, rows in enumerate(pool.map(execute_block, ((p, names) for p in blocks)), 1):
                    for row in rows:
                        stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
                        n_errors += "error" in row
                    n_rows += len(rows)
                    if index % 16 == 0:
                        print(f"{args.split} {index}/{len(blocks)} blocks, {n_rows} rows, {n_errors} errors", flush=True)
    os.link(partial, output)
    partial.unlink()
    source_files = [HERE / path for path in ("panel.py", "routes.py", "run.py", "analyze.py", "PANEL.md", "PROTOCOL.md")]
    source_files.append(ROOT / "spiral_opt.py")
    report = dict(split=args.split, block_count=len(blocks), rows=n_rows, errors=n_errors,
                  workers=args.workers, routes=names, solver_seeds=SEEDS,
                  started_utc=started, elapsed_seconds=time.monotonic()-start,
                  environment=dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                                   system=platform.system(), machine=platform.machine(),
                                   numerical_threads={k: os.environ[k] for k in THREADS}),
                  source_sha256={str(p.relative_to(ROOT)): digest(p) for p in source_files},
                  blocks_sha256=hashlib.sha256(json.dumps(blocks, sort_keys=True).encode()).hexdigest(),
                  selection_sha256=digest(args.selection) if args.selection else None,
                  raw_sha256=digest(output))
    with meta.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    if n_errors:
        raise RuntimeError(f"{n_errors} errors retained in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SIZES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--selection", type=Path)
    run(parser.parse_args())
