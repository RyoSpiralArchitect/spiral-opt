"""Execute one frozen sweep stage and retain every measured result."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy
import scipy
from scipy.optimize import minimize_scalar

from cases import SIZES, cells, make_blocks, make_case
from spiral_bracket import _rank_minima, minimize_bracket_1d
from spiral_refine import CANDIDATES, run_id
from experiments.strategy_sweep.routes import run_route

CONTROLS = ("prev_infill", "prev_combined", "single12", "scipy_bounded")
FIELDS = ("block", "family", "width", "budget", "route", "x", "fun", "gap", "physical",
          "scout_calls", "infill_calls", "refinement_calls", "error")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bounded_control(fun, bounds, budget):
    """Rank grid minima and give each of the best four up to 12 bounded SciPy calls."""
    lo, hi = bounds
    n = budget - 48
    points = [min(hi, lo + (hi-lo)*(i/(n-1))) for i in range(n-1)] + [hi]
    values = [fun(x) for x in points]
    best_index = min(range(n), key=values.__getitem__)
    best_x, best = points[best_index], values[best_index]
    extra = 0

    def refine(x):
        nonlocal extra, best_x, best
        y = fun(x)
        extra += 1
        if y < best:
            best_x, best = x, y
        return y

    for i in _rank_minima(values)[:4]:
        a, b = points[max(0, i-1)], points[min(n-1, i+1)]
        if a < b:
            before = extra
            minimize_scalar(refine, method="bounded", bounds=(a,b),
                            options={"maxiter": 12, "xatol": 1e-12})
            if extra-before > 12:
                raise RuntimeError("SciPy exceeded its bracket allowance")
    return dict(x=best_x, fun=best, physical=n+extra, scout_calls=n,
                infill_calls=0, refinement_calls=extra)


def solve(name, fun, bounds, budget):
    if name in CANDIDATES:
        return run_id(name, fun, bounds, budget)
    if name in ("prev_infill", "prev_combined"):
        return minimize_bracket_1d(fun, bounds, budget, recycle=True, anchored=name=="prev_combined")
    if name == "single12":
        result = run_route("bracket1_12", fun, bounds, budget, None)
        result.update(infill_calls=0, refinement_calls=result["physical"]-result["scout_calls"])
        return result
    if name == "scipy_bounded":
        return bounded_control(fun, bounds, budget)
    raise ValueError(name)


def execute_block(job):
    stage, block, routes = job
    rows = []
    for family, width, budget in cells(stage):
        objective, bounds, minimum, scale = make_case(block, family, width)
        lo, hi = bounds
        for name in routes:
            calls, observed = 0, math.inf

            def counted(x):
                nonlocal calls, observed
                if not lo <= x <= hi or calls >= budget:
                    raise ValueError("bounds or cap violation")
                y = objective(x)
                calls += 1
                if y < observed:
                    observed = y
                return y

            prefix = (block["id"], family, width, budget, name)
            try:
                result = solve(name, counted, bounds, budget)
                x, fun = float(result["x"]), float(result["fun"])
                counts = tuple(result[k] for k in ("scout_calls", "infill_calls", "refinement_calls"))
                gap = (fun - minimum)/scale
                if not (0 < calls == result["physical"] == sum(counts) <= budget and min(counts) >= 0
                        and math.isfinite(gap) and gap >= -1e-11
                        and observed == fun == objective(x)):
                    raise ValueError("external cost or score check failed")
                rows.append((*prefix, x, fun, max(0.0, gap), calls, *counts, ""))
            except Exception as exc:
                rows.append((*prefix, "", "", "", calls, "", "", "", f"{type(exc).__name__}: {exc}"))
    return rows


def run(args):
    stage, output = args.stage, args.output
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if stage == "screen":
        if args.selection:
            raise ValueError("screen must not receive a selection")
        names = list(CANDIDATES)
    else:
        if not args.selection:
            raise ValueError("supply the locked preceding-stage summary")
        selected = json.loads(args.selection.read_text())
        required_stage = "screen" if stage == "race" else "race"
        if selected.get("stage", selected.get("split")) != required_stage:
            raise ValueError("unexpected selection stage")
        names = selected["shortlist"] if stage == "race" else [selected["winner"]]
        if stage == "neighbors":
            center = CANDIDATES[names[0]]
            adjacent = [key for key, spec in CANDIDATES.items()
                        if sum(spec[p] != center[p] for p in center) == 1]
            names = [*names, *adjacent]
        if not names or len(set(names)) != len(names) or not set(names) <= CANDIDATES.keys():
            raise ValueError("invalid selected route list")
    names = tuple(names) + CONTROLS
    partial = output.with_suffix(output.suffix+".partial")
    meta = output.with_name(output.name+".meta.json")
    if output.exists() or meta.exists():
        raise FileExistsError("new output paths required")
    blocks = make_blocks(stage)
    if len(blocks) != SIZES[stage] or [p["id"] for p in blocks] != list(range(len(blocks))):
        raise ValueError("block count or identifier mismatch")
    start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    count = errors = 0
    with partial.open("xb") as binary:
        with gzip.GzipFile(fileobj=binary, filename="", mode="wb", mtime=0, compresslevel=4) as packed:
            with io.TextIOWrapper(packed, encoding="utf8", newline="") as text:
                writer = csv.writer(text, lineterminator="\n")
                writer.writerow(FIELDS)
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for i, batch in enumerate(pool.map(execute_block, ((stage,p,names) for p in blocks)),1):
                        writer.writerows(batch)
                        count += len(batch)
                        errors += sum(bool(row[-1]) for row in batch)
                        if i % max(16, len(blocks)//8) == 0:
                            print(f"{stage} {i}/{len(blocks)} blocks, {count} rows, {errors} errors", flush=True)
    os.link(partial,output)
    partial.unlink()
    files = [ROOT/"spiral_bracket.py", ROOT/"spiral_refine.py", ROOT/"spiral_opt.py",
             ROOT/"experiments/strategy_sweep/panel.py", ROOT/"experiments/strategy_sweep/routes.py"]
    files += [HERE/f for f in ("run.py", "cases.py", "analyze.py", "PROTOCOL.md", "CASES.md")]
    info = dict(stage=stage, rows=count, errors=errors, blocks=len(blocks), cells=cells(stage),
                route_count=len(names), routes=names, started_utc=started, elapsed_seconds=time.monotonic()-start,
                workers=args.workers, platform=platform.system(), machine=platform.machine(),
                python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                raw_sha256=file_hash(output),
                blocks_sha256=hashlib.sha256(json.dumps(blocks,sort_keys=True).encode()).hexdigest(),
                selection_sha256=file_hash(args.selection) if args.selection else None,
                source_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in files})
    with meta.open("x") as stream:
        json.dump(info, stream, indent=2)
        stream.write("\n")
    if errors:
        raise RuntimeError(f"{errors} failed rows preserved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen","race","confirm","transfer","neighbors"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    run(parser.parse_args())
