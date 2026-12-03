"""Prospective scout-initialization study. Run from any directory."""
import argparse
import hashlib
import importlib.util
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HIDDEN_WELL = HERE.parent / "hidden_well" / "run.py"
spec = importlib.util.spec_from_file_location("hidden_well_probe", HIDDEN_WELL)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

CENTER_SEED = 2026120402
WIDTHS = (0.03, 0.12)
SEEDS = (0, 1, 2)
ARMS = ("C512", "G512", "scout_start", "scout_reset")


def phase(center, width, kind, budget, seed=None, x0=None):
    objective = probe.Objective(center, width)
    first_x = None

    def evaluate(x):
        nonlocal first_x
        if first_x is None:
            first_x = x
        return objective(x)

    if kind == "grid":
        x, fun, requests, physical, hits = probe.grid(objective, budget)
    else:
        result = probe.minimize_compact_terminal_1d(
            evaluate, x0=x0, bounds=probe.BOUNDS, seed=seed, max_requests=budget,
            polisher="contract_secant", reuse="tail", session_reuse=True,
            deterministic=True, objective_revision="hidden-well-v1",
        )
        x, fun = result["x"], result["fun"]
        requests, physical, hits = result["n_requests"], result["nfev"], result["n_cache_hits"]
        if first_x != x0:
            raise ValueError(f"initial point mismatch: expected {x0}, saw {first_x}")
    if requests != budget or physical != objective.calls or physical + hits != requests:
        raise ValueError(f"unexpected {kind} call ledger")
    if fun < -1 or fun != objective.lowest or fun != objective.value(x):
        raise ValueError(f"unexpected {kind} incumbent")
    return dict(method=kind, initial_x=x0, best_x=x, best_fun=fun, gap=fun+1,
                discovered=fun < 0, near_optimal=fun+1 <= 0.01,
                logical_requests=requests, physical_calls=physical, cache_hits=hits)


def measure(i, center, width, arm, seed):
    if arm == "C512":
        phases = [phase(center, width, "compact", 512, seed, 0.0)]
    elif arm == "G512":
        phases = [phase(center, width, "grid", 512)]
    else:
        scout = phase(center, width, "grid", 256)
        x0 = scout["best_x"] if arm == "scout_start" else 0.0
        phases = [scout, phase(center, width, "compact", 256, seed, x0)]
    best = min(phases, key=lambda p: p["best_fun"])
    counts = {k: sum(p[k] for p in phases)
              for k in ("logical_requests", "physical_calls", "cache_hits")}
    if counts["logical_requests"] != 512 or counts["physical_calls"] + counts["cache_hits"] != 512:
        raise ValueError(f"unexpected total cost for {arm}")
    return dict(center_id=i, center=center, width=width, arm=arm, solver_seed=seed,
                phases=phases, **{k: best[k] for k in ("best_x", "best_fun", "gap",
                                                       "discovered", "near_optimal")}, **counts)


def summarize(rows):
    summaries, pairs, contrasts = [], [], []
    for width in WIDTHS:
        cases = [r for r in rows if r["width"] == width]
        per_center = {}
        for arm in ARMS:
            group = [r for r in cases if r["arm"] == arm]
            fractions = {}
            for i in range(32):
                matched = [r for r in group if r["center_id"] == i]
                expected_seeds = {None} if arm == "G512" else set(SEEDS)
                if len(matched) != len(expected_seeds) or {r["solver_seed"] for r in matched} != expected_seeds:
                    raise ValueError(f"incomplete center {i} in {arm}")
                fractions[i] = sum(r["near_optimal"] for r in matched) / len(matched)
            per_center[arm] = fractions
            calls = [r["physical_calls"] for r in group]
            summaries.append(dict(width=width, arm=arm, runs=len(group), centers=len(fractions),
                                  center_mean_near_rate=sum(fractions.values()) / len(fractions),
                                  discovered=sum(r["discovered"] for r in group),
                                  near_optimal=sum(r["near_optimal"] for r in group),
                                  logical_requests=sum(r["logical_requests"] for r in group),
                                  physical_calls=sum(calls), physical_call_range=[min(calls), max(calls)]))
        both_positive = 0
        for i in range(32):
            rates = {arm: per_center[arm][i] for arm in ARMS}
            gains = {arm: rates["scout_start"] - rates[arm] for arm in ("C512", "scout_reset")}
            pairs.append(dict(width=width, center_id=i, near_rates=rates, paired_gains=gains))
            both_positive += all(gain > 0 for gain in gains.values())
        comparisons = {}
        for arm in ("C512", "scout_reset"):
            gains = [p["paired_gains"][arm] for p in pairs if p["width"] == width]
            comparisons[arm] = dict(mean_gain=sum(gains)/len(gains), positive=sum(g>0 for g in gains),
                                    tied=sum(g==0 for g in gains), negative=sum(g<0 for g in gains))
        contrasts.append(dict(width=width, controls=comparisons, positive_against_both=both_positive))
    primary = all(c["mean_gain"] >= 0.10 for c in contrasts[0]["controls"].values())
    return dict(arms=summaries, centers=pairs, contrasts=contrasts, primary_threshold_met=primary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    rng = random.Random(CENTER_SEED)
    centers = [rng.uniform(6, 12) * rng.choice((-1, 1)) for _ in range(32)]
    rows = [measure(i, c, w, arm, seed) for i, c in enumerate(centers) for w in WIDTHS
            for arm in ARMS for seed in ((None,) if arm == "G512" else SEEDS)]
    files = [HERE / "PROTOCOL.md", Path(__file__).resolve(), HIDDEN_WELL, ROOT / "spiral_opt.py"]
    result = dict(center_seed=CENTER_SEED, centers=centers,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in files},
                  environment=dict(python=platform.python_version(), numpy=version("numpy"),
                                   scipy=version("scipy"), system=platform.system(),
                                   machine=platform.machine()),
                  summary=summarize(rows), rows=rows)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
