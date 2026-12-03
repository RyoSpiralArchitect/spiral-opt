"""Test infill and anchored refinement on 256 fresh blocks per panel.

Run: python infill_check.py NEW_RAW.jsonl.gz NEW_SUMMARY.json --workers 6
The raw file carries five measured arms per cell and one separate legacy
verification attached to each fixed4 row. Failed runs remain visible.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import gzip
import hashlib
from itertools import groupby, product
import json
import math
import os
from pathlib import Path
import platform
import struct
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import numpy as np
import scipy
from panel import BOUNDS, BUDGETS, FAMILIES, SPLIT_SEEDS, TRANSFER_CELLS, WIDTHS, make_blocks, make_objective
from routes import run_route
from spiral_bracket import minimize_bracket_1d

TARGET = 0.01
BLOCKS = 256
BOOT_REPEATS = 5000
BOOT_SEED = 2026120421
ARMS = ("fixed4", "infill", "anchored", "combined", "fixed1")
SUFFIXES = {"main": ("holdout", 256), "transfer": ("transfer", 128)}
CELLS = {"main": tuple(product(FAMILIES, WIDTHS, BUDGETS)),
         "transfer": tuple((f, w, b) for f, w in TRANSFER_CELLS for b in BUDGETS)}
SOURCES = (Path(__file__).resolve(), HERE/"panel.py", HERE/"routes.py", ROOT/"spiral_opt.py",
           ROOT/"spiral_bracket.py")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bits(x):
    return struct.pack(">d", x)


def measure(objective, cap, arm):
    scouts = cap - (12 if arm == "fixed1" else 48)
    calls, best_x, best, scout_best = 0, None, math.inf, None

    scout_values, after_scout = [], []

    def evaluate(x):
        nonlocal calls, best_x, best, scout_best
        if not BOUNDS[0] <= x <= BOUNDS[1] or calls >= cap:
            raise RuntimeError("out-of-bounds or over-budget objective call")
        value = objective(x)
        if not math.isfinite(value) or value < -1:
            raise RuntimeError("invalid objective value")
        calls += 1
        if value < best:
            best_x, best = x, value
        if calls <= scouts:
            scout_values.append(value)
        else:
            after_scout.append((x, value))
        if calls == scouts:
            scout_best = best
        return value

    if arm in ("fixed1", "archive4"):
        reference_name = "bracket1_12" if arm == "fixed1" else "bracket4_12"
        out = run_route(reference_name, evaluate, BOUNDS, cap, None)
        x, fun = out["x"], out["fun"]
        physical, logical = out["physical"], out["logical"]
        refine_calls, infill_calls = physical-scouts, 0
        refined = int(refine_calls > 0) if arm == "fixed1" else None
        if out["cache_hits"] != 0:
            raise ValueError("unexpected archived cache hits")
    else:
        out = minimize_bracket_1d(evaluate, BOUNDS, cap, recycle=arm in ("infill", "combined"),
                                  anchored=arm in ("anchored", "combined"))
        x, fun = out["x"], out["fun"]
        physical, logical = out["physical"], out["logical"]
        refine_calls, infill_calls = out["refinement_calls"], out["infill_calls"]
        refined = out["refined_brackets"]
        if out["cache_hits"] != 0:
            raise ValueError("unexpected public cache hits")
    if tuple(map(bits, (best_x, best))) != tuple(map(bits, (x, fun))) or objective(x) != fun:
        raise ValueError("independent best-iterate verification failed")
    if calls != physical or logical != physical or not scouts <= calls <= cap:
        raise ValueError("evaluation ledger mismatch")
    if scouts != out["scout_calls"] or bits(scout_best) != bits(out["scout_best"]):
        raise ValueError("initial scout accounting mismatch")
    # Rank distinct-value runs independently of the library's minima implementation.
    groups = [value for value, _ in groupby(scout_values)]
    n_minima = sum((i == 0 or groups[i-1] > v) and (i+1 == len(groups) or groups[i+1] > v)
                   for i, v in enumerate(groups))
    initial = min(1 if arm == "fixed1" else 4, n_minima)
    if "initial_brackets" in out and out["initial_brackets"] != initial:
        raise ValueError("initial bracket count differs from scout observations")
    expected_infill = (4-initial)*12 if arm in ("infill", "combined") else 0
    # The panel's moderate fixed bounds and budgets have representable distinct midpoints.
    if infill_calls != expected_infill or len(after_scout) != infill_calls+refine_calls:
        raise ValueError("post-scout phase length mismatch")
    lo, hi = BOUNDS
    for j, (x, _) in enumerate(after_scout[:infill_calls]):
        i = ((2*j+1)*(scouts-1))//(2*infill_calls)
        left = lo+(hi-lo)*(i/(scouts-1))
        right = hi if i+1 == scouts-1 else lo+(hi-lo)*((i+1)/(scouts-1))
        if bits(x) != bits(left+(right-left)*0.5):
            raise ValueError("observed infill coordinate differs from assigned grid midpoint")
    if refined is not None and not (0 <= refined <= initial and refine_calls <= 12*refined):
        raise ValueError("invalid refinement bracket count")
    if min(refine_calls, infill_calls) < 0 or scouts+refine_calls+infill_calls != physical:
        raise ValueError("stage accounting mismatch")
    if refine_calls > cap-scouts or (arm not in ("infill", "combined") and infill_calls):
        raise ValueError("invalid allocation")
    return dict(x=x, fun=fun, gap=fun+1.0, hit=fun+1.0 <= TARGET, physical=calls, logical=logical,
                scout_calls=scouts, scout_best=scout_best, refinement_calls=refine_calls,
                initial_brackets=initial, refined_brackets=refined,
                post_infill_best=min([scout_best]+[v for _,v in after_scout[:infill_calls]]),
                infill_calls=infill_calls, unused=cap-calls)


def run_block(job):
    split, block = job
    rows = []
    for family, width, cap in CELLS[split]:
        objective = make_objective(block, family, width)
        for arm in ARMS:
            row = dict(panel=split, block=block["id"], family=family, width=width, budget=cap, arm=arm)
            try:
                measured = measure(objective, cap, arm)
                row.update(measured)
                if arm == "fixed4":
                    verification = measure(objective, cap, "archive4")
                    row["archive4_verification"] = verification
                    for key in ("x", "fun", "scout_best"):
                        if bits(measured[key]) != bits(verification[key]):
                            raise ValueError(f"archived bracket4_12 binary64 mismatch at {key}")
                    for key in ("physical", "logical", "scout_calls", "refinement_calls", "unused"):
                        if measured[key] != verification[key]:
                            raise ValueError(f"archived bracket4_12 accounting mismatch at {key}")
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def summarize_group(group, boot):
    # Every group is rectangular with one row per block, cell and arm.
    group = sorted(group, key=lambda r: (r["block"], r["family"], r["width"], r["budget"]))
    arms = {}
    by_arm = {}
    for arm in ARMS:
        rows = [r for r in group if r["arm"] == arm]
        by_arm[arm] = rows
        stage_keys = ("scout_calls", "refinement_calls", "infill_calls", "physical", "logical", "unused",
                      "initial_brackets", "refined_brackets")
        means = {key: sum(r[key] for r in rows)/len(rows) for key in stage_keys}
        n_hit = sum(r["hit"] for r in rows)
        failures = Counter()
        for r in rows:
            if not r["hit"]:
                level = "negative" if r["scout_best"] < 0 else "nonnegative"
                failures[f"scout_{level}"] += 1
        arms[arm] = dict(rows=len(rows), target_hits=n_hit, target_rate=n_hit/len(rows),
                         mean_counts=means, physical_range=[min(r["physical"] for r in rows),
                                                          max(r["physical"] for r in rows)],
                         final_failures_by_scout_value=dict(scout_negative=failures["scout_negative"],
                                                           scout_nonnegative=failures["scout_nonnegative"]))
    pairs = {}
    for candidate, control in (("infill", "fixed4"), ("combined", "fixed4"), ("anchored", "fixed4"),
                               ("combined", "anchored"), ("combined", "infill"),
                               ("combined", "fixed1"), ("infill", "fixed1"), ("fixed4", "fixed1")):
        a, b = by_arm[candidate], by_arm[control]
        a_hits = np.array([r["hit"] for r in a], dtype=np.int8)
        b_hits = np.array([r["hit"] for r in b], dtype=np.int8)
        gains = a_hits-b_hits
        by_block = gains.reshape(BLOCKS, -1).mean(axis=1)
        ci = np.quantile(by_block[boot].mean(axis=1), [0.025, 0.975], method="linear")
        pairs[f"{candidate}_minus_{control}"] = dict(gain=float(gains.mean()), percentile_ci95=ci.tolist(),
                              mean_extra_physical=arms[candidate]["mean_counts"]["physical"]
                                                  - arms[control]["mean_counts"]["physical"],
                              both_hit=int((a_hits*b_hits).sum()),
                              candidate_only=int((gains>0).sum()), control_only=int((gains<0).sum()),
                              both_miss=int(((1-a_hits)*(1-b_hits)).sum()),
                              blocks_positive=int((by_block>0).sum()), blocks_negative=int((by_block<0).sum()),
                              blocks_tied=int((by_block==0).sum()))
    return dict(blocks=BLOCKS, arms=arms, paired=pairs)


def summarize_panels(rows):
    boot = np.random.default_rng(BOOT_SEED).integers(0, BLOCKS, size=(BOOT_REPEATS, BLOCKS))
    results = {}
    for split in SUFFIXES:
        panel_rows = [r for r in rows if r["panel"] == split]
        families = sorted({c[0] for c in CELLS[split]})
        by_cell = {}
        for row in panel_rows:
            by_cell.setdefault((row["family"], row["width"], row["budget"]), []).append(row)
        results[split] = dict(
            overall=summarize_group(panel_rows, boot),
            families={f: summarize_group([r for r in panel_rows if r["family"]==f], boot) for f in families},
            cells=[dict(family=f, width=w, budget=b, **summarize_group(values, boot))
                   for (f, w, b), values in sorted(by_cell.items())])
    flat = results["transfer"]["families"]["flat_needle"]
    main = results["main"]["overall"]

    def gate(arm, threshold):
        def gain(summary):
            pair = summary["paired"][f"{arm}_minus_fixed4"]
            return Fraction(pair["candidate_only"]-pair["control_only"], summary["arms"][arm]["rows"])
        checks = dict(flat_gain_above_or_equal_threshold=gain(flat) >= threshold,
                      flat_lower_ci_above_zero=flat["paired"][f"{arm}_minus_fixed4"]["percentile_ci95"][0]>0,
                      main_gain_at_least_minus_half_point=gain(main) >= Fraction(-1,200))
        return dict(transfer_flat_needle_threshold=float(threshold), checks=checks, passed=all(checks.values()))

    gates = {"infill": gate("infill", Fraction(1,100)), "combined": gate("combined", Fraction(1,20))}
    primary = "combined" if gates["combined"]["passed"] else ("infill" if gates["infill"]["passed"] else "fixed4")
    return results, dict(gates=gates, primary=primary)


def narrow_breakdown(rows):
    """Condition the narrow flat-needle endpoint on the arm's initial grid observation."""
    rows = [r for r in rows if (r["family"],r["width"],r["budget"])==("flat_needle",0.015,256)]
    ref = {r["block"]: r for r in rows if r["arm"]=="fixed4"}
    out = {}
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        strata = {}
        for had_signal in (True,False):
            subset = [r for r in arm_rows if (r["scout_best"]<0)==had_signal]
            strata["scout_negative" if had_signal else "scout_nonnegative"] = dict(
                cases=len(subset), scout_target_hits=sum(r["scout_best"]+1 <= TARGET for r in subset),
                post_infill_discoveries=sum(r["post_infill_best"]<0 for r in subset),
                post_infill_target_hits=sum(r["post_infill_best"]+1 <= TARGET for r in subset),
                final_discoveries=sum(r["fun"]<0 for r in subset), final_target_hits=sum(r["hit"] for r in subset),
                gained_vs_fixed4_blocks=[r["block"] for r in subset if r["hit"] and not ref[r["block"]]["hit"]],
                lost_vs_fixed4_blocks=[r["block"] for r in subset if not r["hit"] and ref[r["block"]]["hit"]])
        out[arm] = strata
    return out


def run(args):
    if args.workers < 1 or args.raw.resolve() == args.summary.resolve():
        raise ValueError("positive worker count and distinct output paths required")
    if args.raw.exists() or args.summary.exists():
        raise FileExistsError("outputs must be new")
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in SOURCES}
    panels = {s: make_blocks(stream, start+BLOCKS)[start:] for s, (stream, start) in SUFFIXES.items()}
    jobs = [(s,b) for s, blocks in panels.items() for b in blocks]
    rows = []
    with args.raw.open("xb") as binary:
        with gzip.GzipFile(filename="", fileobj=binary, mode="wb", mtime=0, compresslevel=3) as stream:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for n, block_rows in enumerate(pool.map(run_block, jobs), 1):
                    for row in block_rows:
                        stream.write((json.dumps(row, separators=(",",":"), allow_nan=False)+"\n").encode())
                    rows.extend(block_rows)
                    if n%32 == 0:
                        print(f"{n}/{len(jobs)} blocks, {len(rows)} measured rows", flush=True)
    expected = {(s, b["id"], *c, a) for s, blocks in panels.items() for b in blocks
                for c in CELLS[s] for a in ARMS}
    actual = {(r["panel"], r["block"], r["family"], r["width"], r["budget"], r["arm"]) for r in rows}
    errors = sum("error" in r for r in rows)
    if actual != expected or len(rows) != len(expected) or errors:
        raise RuntimeError(f"incomplete or invalid results ({errors} error rows); inspect raw output")
    if hashes != {str(p.relative_to(ROOT)): sha256(p) for p in SOURCES}:
        raise RuntimeError("measured sources changed during execution")
    verification = [r["archive4_verification"] for r in rows if r["arm"]=="fixed4"]
    panels_out, decision = summarize_panels(rows)
    result = dict(measured_rows=len(rows), errors=errors, cases=len(rows)//len(ARMS),
                  archive4_checks=dict(separate_runs=len(verification), mismatches=0,
                                       physical_calls=sum(r["physical"] for r in verification)),
                  bootstrap=dict(unit="paired block", seed=BOOT_SEED, draws=BOOT_REPEATS,
                                 interval="percentile 95%", quantile_method="linear"),
                  target_gap=TARGET, decision=decision, workers=args.workers, panels=panels_out,
                  flat_needle_width015_budget256=narrow_breakdown(rows),
                  generator={s:dict(split=stream, seed=SPLIT_SEEDS[stream], start=start,
                                    stop=start+BLOCKS, blocks=panels[s])
                             for s,(stream,start) in SUFFIXES.items()},
                  environment=dict(python=platform.python_version(), numpy=np.__version__,
                                   scipy=scipy.__version__, machine=platform.machine(), system=platform.system()),
                  source_sha256=hashes, raw_sha256=sha256(args.raw))
    with args.summary.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args())
