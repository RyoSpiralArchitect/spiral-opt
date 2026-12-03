"""Measure when to return from gap exploration to local refinement."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.allocation_sweep import relief, study as common
from experiments.terminal_sweep import solver
from spiral_refine_schedule import run_schedule


LEGACY, PARENT = common.CONTROL, "r-spread-steep-off"
CONTROLS = (LEGACY, PARENT)
PANELS = {"screen": {"familiar": (512, 202612048101), "affine": (512, 202612048102)},
          "confirm": {"familiar": (8192, 202612048103)}, "transfer": {"affine": (4096, 202612048104)}}
BOOT_SEED, DRAWS = 202612048111, 5000
CUTOFFS = (2, 4, 6, 8, 12, 16, 24, 32)
COLUMNS = ("domain", *common.COLUMNS, "cutoff", "terminal_explore_calls", "terminal_polish_calls",
           "prefix_sha256", "parent_prefixes", "parent_terminal_explore_calls")
SOURCES = (*common.SOURCES, "experiments/allocation_sweep/relief.py",
           "experiments/terminal_sweep/solver.py", "experiments/terminal_sweep/study.py")


def blocks_for(stage):
    out = {}
    for domain, (count, seed) in PANELS[stage].items():
        split = "transfer" if domain == "affine" else "confirm"
        with patch.dict(common.cases.SIZES, {split: count}), patch.dict(common.cases.SPLIT_SEEDS, {split: seed}):
            out[domain] = common.cases.make_blocks(split)
    centers = [b["center"] for bs in out.values() for b in bs]
    if len(set(centers)) != len(centers):
        raise ValueError("duplicate generated center")
    return out


def cells_for(domain):
    return common.design("transfer" if domain == "affine" else "confirm")


def binary_hash(blob):
    return hashlib.sha256(blob).hexdigest()


def measure(arm, objective, bounds, budget, minimum, scale, capture):
    scout_n = budget - 48
    row = dict(arm=arm, error="", trace_sha256="")
    paid = bytearray()
    best, best_x, scout_best = math.inf, None, None
    calls = 0
    witness = None
    late_explore = {}

    def counted(x):
        nonlocal best, best_x, scout_best, calls
        if calls >= budget or not bounds[0] <= x <= bounds[1]:
            raise ValueError("out of bounds or over budget")
        calls += 1
        y = float(objective(x))
        if not math.isfinite(y):
            raise ValueError("non-finite objective output")
        paid.extend(common.PAIR.pack(x, y))
        if y < best:
            best, best_x = y, x
        if calls == scout_n:
            scout_best = best
        return y

    try:
        if arm == LEGACY:
            result = run_schedule(arm, counted, bounds, budget)
            explore, polish = result["infill_calls"], result["refinement_calls"]
        elif arm == PARENT:
            result = relief.run_rule(arm, counted, bounds, budget, capture=True)
            explore, polish = result["explore_calls"], result["polish_calls"]
            actions = result["trace"]
            for cutoff in CUTOFFS:
                late_explore[cutoff] = sum(e[0] in ("spread", "contrast") for e in actions[budget-cutoff:])
            row["parent_prefixes"] = "|".join(
                f"{k}={binary_hash(paid[:common.PAIR.size*(budget-k)])}" for k in CUTOFFS)
        else:
            result = solver.run_rule(arm, counted, bounds, budget, capture=capture)
            explore, polish = result["explore_calls"], result["polish_calls"]
            cutoff = solver.RULES[arm][0]
            terminal = result["terminal_explore_calls"] + result["terminal_polish_calls"]
            prefix = binary_hash(paid[:common.PAIR.size*(budget-cutoff)])
            if (terminal != result["terminal_calls"] or terminal != max(0, calls-(budget-cutoff))
                    or not (0 <= result["terminal_explore_calls"] <= explore
                            and 0 <= result["terminal_polish_calls"] <= polish)
                    or prefix != result["prefix_sha256"]):
                raise ValueError("terminal ledger or cutoff prefix failed")
            row.update(cutoff=cutoff, terminal_explore_calls=result["terminal_explore_calls"],
                       terminal_polish_calls=result["terminal_polish_calls"], prefix_sha256=prefix)

        digest = binary_hash(paid)
        if (result["cache_hits"] != 0 or result["scout_calls"] != scout_n or scout_best != result["scout_best"]
                or not (calls == result["logical"] == result["physical"] == scout_n+explore+polish <= budget)
                or min(explore, polish) < 0
                or common.PAIR.pack(best_x, best) != common.PAIR.pack(result["x"], result["fun"])):
            raise ValueError("observation or callback ledger mismatch")
        if arm != LEGACY:
            if (result["evaluations_sha256"] != digest or len(bytes.fromhex(result["trace_sha256"])) != 32):
                raise ValueError("evaluation or decision digest mismatch")
            row["trace_sha256"] = result["trace_sha256"]
        row.update(x=best_x, fun=best, gap=common.gap(best, minimum, scale),
                   scout_gap=common.gap(scout_best, minimum, scale), logical=calls, scout_calls=scout_n,
                   explore_calls=explore, polish_calls=polish)
        if capture:
            events = result.get("trace")
            if arm != LEGACY:
                fn = relief.trace_digest if arm == PARENT else solver.trace_digest
                if (len(events) != calls or fn(arm, bounds, budget, events) != row["trace_sha256"]
                        or b"".join(common.PAIR.pack(*e[-2:]) for e in events) != paid):
                    raise ValueError("recorded decision sequence does not reproduce observation sequence")
            witness = dict(evaluations=list(common.PAIR.iter_unpack(paid)), decisions=events)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row.update(physical=calls, evaluations_sha256=binary_hash(paid),
               scout_sha256=binary_hash(paid[:common.PAIR.size*scout_n]))
    return row, paid, witness, late_explore


def execute(job):
    domain, block, arms = job
    batch, examples = [], {}
    for family, width, budget in cells_for(domain):
        objective, bounds, minimum, scale = common.cases.make_case(block, family, width)
        capture = block["id"] == 0 and (family, width, budget) == cells_for(domain)[0]
        legacy, parent, parent_late = None, None, {}
        for arm in arms:
            row, history, witness, late = measure(arm, objective, bounds, budget, minimum, scale, capture)
            row.update(domain=domain, block=block["id"], family=family, width=width, budget=budget)
            if arm == LEGACY:
                legacy = history
            elif history[:(budget-48)*common.PAIR.size] != legacy[:(budget-48)*common.PAIR.size]:
                row["error"] = row["error"] or "scout differs from legacy scout"
            if arm == PARENT:
                parent, parent_late = history, late
            elif arm not in CONTROLS and not row["error"]:
                k = row["cutoff"]
                end = (budget-k)*common.PAIR.size
                if len(parent) < end or history[:end] != parent[:end] or k not in parent_late:
                    row["error"] = "external pre-cutoff observations disagree with parent"
                else:
                    row["parent_terminal_explore_calls"] = parent_late[k]
            if capture and witness is not None:
                examples[arm] = dict(block=block["id"], family=family, width=width, budget=budget,
                                     evaluations_sha256=row["evaluations_sha256"], trace_sha256=row["trace_sha256"],
                                     **witness)
            batch.append(row)
    return batch, examples


class Metrics(common.Metrics):
    def __init__(self):
        super().__init__()
        self.terminal_explore = self.terminal_polish = self.parent_terminal_explore = self.term_rows = 0

    def add(self, row):
        super().add(row)
        if row["arm"] not in CONTROLS:
            self.term_rows += 1
            self.terminal_explore += row["terminal_explore_calls"]
            self.terminal_polish += row["terminal_polish_calls"]
            self.parent_terminal_explore += row["parent_terminal_explore_calls"]

    def report(self):
        result = super().report()
        for key in ("terminal_explore", "terminal_polish", "parent_terminal_explore"):
            result[f"mean_{key}_calls"] = getattr(self, key)/self.term_rows if self.term_rows else None
        return result


def ranking(domains, mismatches):
    """Exact integer comparisons because both screen domains contain equally many matched cases."""
    keys = {}
    penalties = {}
    for arm in solver.RULES:
        if mismatches[arm]:
            continue
        penalty, strict, primary = 0, [], 0
        for scores in domains.values():
            row, parent, legacy = scores[arm], scores[PARENT], scores[LEGACY]
            n, hits = row["rows"], row["primary_hits"]
            penalty = max(penalty, 400*(parent["primary_hits"]-hits)-n, 400*(legacy["primary_hits"]-hits))
            strict.append(row["strict_hits"] - max(legacy["strict_hits"], parent["strict_hits"]))
            primary += hits
        keys[arm] = (penalty, -min(strict), -sum(strict), -primary, arm)
        penalties[arm] = penalty
    ranked = sorted(keys, key=keys.get)
    return ranked, [arm for arm in ranked if penalties[arm] == 0]


def load_selection(path, hashes):
    if path is None:
        raise ValueError("holdout requires a locked screen summary")
    report = json.loads(path.read_text())
    expected_rows = sum(n for n, _ in PANELS["screen"].values()) * 16 * (len(solver.RULES)+2)
    if (report["stage"] != "screen" or report["interrupted"] or report["errors"] or report["rows"] != expected_rows
            or report["source_sha256"] != hashes or set(report["domains"]) != set(PANELS["screen"])):
        raise ValueError("screen summary is incomplete or uses different source")
    ranked, eligible = ranking(report["domains"], report["paired_cost_mismatches"])
    if (not ranked or ranked != report["ranked"] or eligible != report["eligible"]
            or report["fallback"] != (not eligible) or ranked[0] != report["winner"]):
        raise ValueError("screen summary does not reproduce winner")
    return ranked[0]


def bootstrap(vectors):
    # Reuse whole matched blocks across each of the four contrast columns.
    n = len(vectors)
    columns = tuple(zip(*vectors))
    denom = 16*n
    samples = [[] for col in columns]
    rng = random.Random(BOOT_SEED)
    for _ in range(DRAWS):
        ids = [rng.randrange(n) for _ in range(n)]
        for col, draws in zip(columns, samples):
            draws.append(sum(col[i] for i in ids)/denom)
    result = {arm: {} for arm in CONTROLS}
    for j, (arm, name) in enumerate((a, k) for a in CONTROLS for k in ("primary", "strict")):
        sample = sorted(samples[j])
        result[arm][name] = dict(gain=sum(columns[j])/denom, ci95=[common.quantile(sample, p) for p in (.025, .975)])
    return result


def gates(scores, arm, paired, equal):
    n = scores[arm]["rows"]
    parent_difference = scores[arm]["primary_hits"] - scores[PARENT]["primary_hits"]
    checks = dict(equal_cost_each_pair=equal,
                  primary_positive_vs_legacy=paired[LEGACY]["primary"]["gain"] > 0,
                  primary_lower_positive_vs_legacy=paired[LEGACY]["primary"]["ci95"][0] > 0,
                  primary_within_quarter_point_of_parent=400*parent_difference >= -n,
                  strict_positive_vs_legacy=paired[LEGACY]["strict"]["gain"] > 0,
                  strict_lower_positive_vs_legacy=paired[LEGACY]["strict"]["ci95"][0] > 0)
    legacy = dict(checks=checks.copy(), passed=all(checks.values()))
    checks.update(strict_positive_vs_parent=paired[PARENT]["strict"]["gain"] > 0,
                  strict_lower_positive_vs_parent=paired[PARENT]["strict"]["ci95"][0] > 0)
    return legacy, dict(checks=checks, passed=all(checks.values()))


def run(stage, output, workers, selection):
    if workers < 1 or (stage == "screen" and selection is not None):
        raise ValueError("invalid worker count or screen selection input")
    hashes = {p: common.sha(ROOT/p) for p in SOURCES}
    winner = None if stage == "screen" else load_selection(selection, hashes)
    arms = (*CONTROLS, *(sorted(solver.RULES) if winner is None else [winner]))
    panels = blocks_for(stage)
    jobs = [(domain, b, arms) for domain, blocks in panels.items() for b in blocks]
    output.mkdir(parents=True, exist_ok=False)
    block_data = json.dumps(panels, sort_keys=True, separators=(",", ":"))
    with common.compressed(output/"blocks.json.gz") as f:
        f.write(block_data)
    def bucket():
        return {arm: Metrics() for arm in arms}
    overall = bucket()
    domains = {d: bucket() for d in panels}
    families = {f: bucket() for d in panels for f, _, _ in cells_for(d)}
    cells = {c: bucket() for d in panels for c in cells_for(d)}
    total = errors = cost = prefix_checks = 0
    mismatches = Counter({arm: 0 for arm in arms if arm != LEGACY})
    vectors, examples, failures = [], {}, []
    interrupted = None
    raw = output/"trials.csv.gz"
    try:
        with common.compressed(raw) as f, ProcessPoolExecutor(max_workers=workers) as pool:
            writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
            writer.writeheader()
            for j, (rows, witnesses) in enumerate(pool.map(execute, jobs)):
                domain, block, _ = jobs[j]
                design = cells_for(domain)
                if len(rows) != len(design)*len(arms):
                    raise ValueError("incomplete block")
                if witnesses:
                    examples[domain] = witnesses
                delta = [0, 0, 0, 0]
                for i, cell in enumerate(design):
                    group = rows[i*len(arms):(i+1)*len(arms)]
                    for arm, row in zip(arms, group):
                        if (row["domain"], row["block"], row["family"], row["width"], row["budget"], row["arm"]) != (
                                domain, block["id"], *cell, arm):
                            raise ValueError("unexpected result identity")
                        writer.writerow(row)
                        total += 1
                        cost += row["physical"]
                        if arm != LEGACY:
                            mismatches[arm] += any(row["physical"] != ref["physical"] for ref in group[:2])
                        if row["error"]:
                            errors += 1
                            if len(failures) < 8:
                                failures.append(row)
                            continue
                        for stats in (overall, domains[domain], families[cell[0]], cells[cell]):
                            stats[arm].add(row)
                        if arm not in CONTROLS:
                            prefix_checks += 1
                    if winner and not any(r["error"] for r in group):
                        for k, reference in enumerate(group[:2]):
                            for m, threshold in enumerate((common.PRIMARY, common.STRICT)):
                                delta[k*2+m] += int(group[2]["gap"] <= threshold) - int(reference["gap"] <= threshold)
                if winner:
                    vectors.append(delta)
                if (j+1) % max(1, len(jobs)//8) == 0:
                    print(f"{stage} {j+1}/{len(jobs)} blocks, {total} trials, {errors} errors", flush=True)
    except Exception as exc:
        interrupted = f"{type(exc).__name__}: {exc}"
    exfile = output/"examples.json.gz"
    with common.compressed(exfile) as f:
        json.dump(examples, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
    summary = dict(stage=stage, blocks=len(jobs), domain_blocks={d:len(bs) for d,bs in panels.items()},
                   seeds={d:spec[1] for d,spec in PANELS[stage].items()}, blocks_sha256=binary_hash(block_data.encode()),
                   raw_sha256=common.sha(raw), examples_sha256=common.sha(exfile), rows=total, errors=errors,
                   interrupted=interrupted, error_examples=failures, paid_objective_calls=cost, audit_only_calls=0,
                   exact_prefix_checks=prefix_checks, paired_cost_mismatches=dict(mismatches),
                   source_sha256=hashes, selection_sha256=common.sha(selection) if selection else None,
                   workers=workers, python=platform.python_version(), platform=platform.platform(),
                   primary=common.PRIMARY, strict=common.STRICT, bootstrap_seed=BOOT_SEED, bootstrap_draws=DRAWS)
    complete = (total == len(jobs)*len(arms)*16 and not interrupted and not errors and
                set(examples) == set(panels) and all(set(w) == set(arms) for w in examples.values()))
    def report(stats):
        return {arm: value.report() for arm, value in stats.items()}
    if complete:
        scores = report(overall)
        by_domain = {k:report(v) for k,v in domains.items()}
        summary.update(overall=scores, domains=by_domain, families={k:report(v) for k,v in families.items()},
                       cells={f"{f}/{w}/{b}":report(v) for (f,w,b),v in cells.items()})
        if stage == "screen":
            ranked, eligible = ranking(by_domain, mismatches)
            summary.update(winner=ranked[0] if ranked else None, ranked=ranked, eligible=eligible, fallback=not eligible)
        else:
            paired = bootstrap(vectors)
            legacy_gate, joint_gate = gates(scores, winner, paired, not any(mismatches.values()))
            summary.update(winner=winner, paired=paired, legacy_gate=legacy_gate, gate=joint_gate)
    else:
        summary.update(gate=dict(passed=False, reason="incomplete or failed measurement"))
    with (output/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    if not complete or not summary.get("winner"):
        raise RuntimeError(f"invalid measurement recorded in {output}")
    print(f"{stage} done: {summary['winner']}, {total} rows, {cost} paid calls", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=PANELS)
    parser.add_argument("output", type=Path, help="new directory for recorded measurements")
    parser.add_argument("--selection", type=Path, help="locked screen summary for a holdout")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.stage, args.output, args.workers, args.selection)
