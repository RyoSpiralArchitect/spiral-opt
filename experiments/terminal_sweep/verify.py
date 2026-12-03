"""Independently audit a stop-exploring screen and its locked verification panels."""
import argparse
from array import array
import csv
import gzip
import hashlib
from itertools import groupby, product
import json
import math
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.allocation_sweep import relief, route_verify, verify as old
from experiments.refinement_sweep import cases
from spiral_refine_schedule import run_schedule

BASE = "p12-interleave"
PARENT = "r-spread-steep-off"
CONTROLS = (BASE, PARENT)
CUTOFFS = (2, 4, 6, 8, 12, 16, 24, 32)
CANDIDATES = {f"t{k}-{mode}": k for k, mode in product(CUTOFFS, ("active", "reopen", "vertex"))}
DESIGN = {"screen": {"familiar": (512, 202612048101), "affine": (512, 202612048102)},
          "confirm": {"familiar": (8192, 202612048103)}, "transfer": {"affine": (4096, 202612048104)}}
BOOT_SEED = 202612048111
require = old.require


def historical_centers():
    seen = old.prior_centers("relief")
    for series in (old.RELIEF_STAGES, route_verify.STAGES):
        for stage in series:
            old.new_panel(stage, seen, series)
    require(len(seen) == 23488, "unexpected number of distinct historical centers")
    return seen


def panels(stage, directory, seen, summary):
    path = directory / "blocks.json.gz"
    raw = gzip.decompress(path.read_bytes())
    require(hashlib.sha256(raw).hexdigest() == summary["blocks_sha256"], "block archive digest mismatch")
    archived = json.loads(raw)
    domains = DESIGN[stage]
    require(set(archived) == set(domains) and summary["domain_blocks"] == {d:n for d,(n,_) in domains.items()}
            and summary["seeds"] == {d:s for d,(_,s) in domains.items()}, "unexpected domain configuration")
    result = {}
    for domain, (n, seed) in domains.items():
        affine = domain == "affine"
        points = old.archived_draws(n, seed, "transfer" if affine else "confirm")
        require(points == archived[domain], "native regenerated parameters differ from the measured archive")
        centers = {p["center"] for p in points}
        require(len(centers) == n and seen.isdisjoint(centers), "overlapping parameter blocks")
        seen.update(centers)
        families = old.NOVEL if affine else old.KNOWN
        cells = list(product(families, (0.015, 0.06), (256, 512)))
        result[domain] = (points, cells)
    return result


class ArmRecords(old.Records):
    def __init__(self, blocks, cells):
        super().__init__(blocks, cells)
        self.tail_explore = array("H", [0]) * (blocks*len(cells))
        self.tail_polish = array("H", [0]) * (blocks*len(cells))
        self.parent_explore = array("H", [0]) * (blocks*len(cells))

    def record(self, idx, row, block, cell, parent_digests):
        self.add(idx, row, block, cell)
        k = CANDIDATES.get(row["arm"])
        if k is None:
            require(not row["prefix_sha256"], "a control unexpectedly has a terminal prefix")
            return
        physical = self.calls[idx]
        budget = cell[2]
        cut_explore, cut_polish = int(row["terminal_explore_calls"]), int(row["terminal_polish_calls"])
        require(int(row["cutoff"]) == k and min(cut_explore, cut_polish) >= 0
                and cut_explore <= self.explore[idx] and cut_polish <= self.polish[idx]
                and cut_explore + cut_polish == max(0, physical - (budget-k)), "bad terminal cost")
        require(row["prefix_sha256"] == parent_digests[k], "different pre-cutoff trajectory")
        self.tail_explore[idx], self.tail_polish[idx] = cut_explore, cut_polish
        parent_explore = int(row["parent_terminal_explore_calls"])
        require(0 <= parent_explore <= cut_explore+cut_polish, "bad parent tail cost")
        self.parent_explore[idx] = parent_explore

    def compare_metrics(self, ids, saved, is_candidate):
        values = old.check_metrics(self, ids, saved)
        for level,key in (("target_rate","primary_hits"),("strict_rate","strict_hits")):
            values[level] = values[key] / len(ids)
            require(values[level] == saved[level], "wrong hit rate")
        if is_candidate:
            for name, column in (("mean_terminal_explore_calls", self.tail_explore),
                                 ("mean_terminal_polish_calls", self.tail_polish),
                                 ("mean_parent_terminal_explore_calls", self.parent_explore)):
                value = sum(column[i] for i in ids) / len(ids)
                require(math.isclose(saved[name], value, abs_tol=1e-13), f"terminal metric mismatch: {name}")
                values[name] = value
        return values


def ranking(scores):
    def key(arm):
        deficits, strict_diffs, primary = [], [], []
        for table in scores.values():
            score = table[arm]
            den = score["rows"]
            own = score["primary_hits"]
            # Multiplying by 400 implements the 0.25-point tolerance exactly.
            deficits.extend([400*(table[BASE]["primary_hits"]-own),
                             400*(table[PARENT]["primary_hits"]-own)-den])
            strict_diffs.append(score["strict_hits"] - max(table[c]["strict_hits"] for c in CONTROLS))
            primary.append(own)
        return max(0, *deficits), -min(strict_diffs), -sum(strict_diffs), -sum(primary), arm
    ordered = sorted(CANDIDATES, key=key)
    eligible = [a for a in ordered if key(a)[0] == 0]
    return ordered, eligible


def compare_bootstrap(winner, baseline, num_cells, saved):
    paired = old.paired_inference(winner, baseline, num_cells, BOOT_SEED)
    for level, _ in old.LEVELS:
        a, b = paired[level], saved[level]
        require(len(b["ci95"]) == 2 and all(math.isclose(x, y, abs_tol=1e-13)
                for x,y in zip([a["gain"], *a["ci95"]], [b["gain"], *b["ci95"]])), "paired estimate mismatch")
    return paired


def replay(row, block, cell):
    from experiments.terminal_sweep import solver
    arm = row["arm"]
    fn, bounds, _, _ = cases.make_case(block, cell[0], cell[1])
    observed = bytearray()
    def pay(x):
        y = fn(x)
        observed.extend(old.PAIR.pack(x,y))
        return y
    if arm == BASE:
        result = run_schedule(arm, pay, bounds, cell[2])
    else:
        kernel = relief if arm == PARENT else solver
        result = kernel.run_rule(arm, pay, bounds, cell[2], capture=True)
        require(kernel.trace_digest(arm,bounds,cell[2],result["trace"]) == row["trace_sha256"],
                "decision replay mismatch")
    require(result["physical"] == len(observed)//old.PAIR.size == int(row["physical"]) and
            hashlib.sha256(observed).hexdigest() == row["evaluations_sha256"] and
            old.PAIR.pack(result["x"],result["fun"]) == old.PAIR.pack(float(row["x"]),float(row["fun"])),
            "numerical replay mismatch")
    n_scout = cell[2] - 48
    lo, hi = bounds
    grid = [min(hi, lo+(hi-lo)*(i/(n_scout-1))) for i in range(n_scout-1)] + [hi]
    require(all(old.PAIR.unpack_from(observed, i*16)[0].hex() == x.hex()
                for i,x in enumerate(grid)), "uniform grid changed")
    require(hashlib.sha256(observed[:n_scout*16]).hexdigest() == row["scout_sha256"], "scout replay mismatch")
    if arm in CANDIDATES:
        n = (cell[2] - CANDIDATES[arm])*old.PAIR.size
        require(hashlib.sha256(observed[:n]).hexdigest() == row["prefix_sha256"], "replay prefix mismatch")
    if arm == PARENT:
        for k, dig in parse_prefixes(row).items():
            require(hashlib.sha256(observed[:(cell[2]-k)*old.PAIR.size]).hexdigest() == dig,
                    "parent prefix reconstruction mismatch")
    return result["physical"]


def parse_prefixes(row):
    pairs = dict(field.split("=", 1) for field in row["parent_prefixes"].split("|"))
    prefixes = {int(k): digest for k, digest in pairs.items()}
    require(set(prefixes) == set(CUTOFFS) and all(old.check_digest(d) for d in prefixes.values()),
            "missing parent pre-cutoff digests")
    return prefixes


def audit_stage(stage, directory, prior, selection=None):
    from experiments.terminal_sweep import solver
    require(set(solver.RULES) == set(CANDIDATES), "candidate search space differs from protocol")
    sp = directory / "summary.json"
    summary = json.loads(sp.read_text())
    raw = directory / "trials.csv.gz"
    require(summary["stage"] == stage and not summary["errors"] and not summary.get("interrupted")
            and old.file_hash(raw) == summary["raw_sha256"]
            and old.file_hash(directory / "examples.json.gz") == summary["examples_sha256"], "failed stage or archive mismatch")
    hashes = summary["source_sha256"]
    required = {"experiments/terminal_sweep/solver.py", "experiments/terminal_sweep/study.py",
                "experiments/allocation_sweep/relief.py", "experiments/allocation_sweep/solver.py",
                "experiments/refinement_sweep/cases.py", "experiments/strategy_sweep/panel.py",
                "spiral_refine.py", "spiral_refine_schedule.py"}
    require(required <= set(hashes) and all(old.file_hash(ROOT/f) == h for f,h in hashes.items()), "source set mismatch")
    require(summary["bootstrap_seed"] == BOOT_SEED and summary["bootstrap_draws"] == 5000
            and summary["primary"] == 0.01 and summary["strict"] == 0.001, "changed analysis parameters")
    cohorts = panels(stage, directory, prior, summary)
    with gzip.open(directory/"examples.json.gz", "rt") as f:
        examples = json.load(f)
    winner = summary["winner"]
    arms = [*CONTROLS, *(CANDIDATES if stage == "screen" else [winner])]
    if selection:
        require(selection == (winner, summary["selection_sha256"]), "winner or selection file changed")
    else:
        require(stage == "screen" and not summary.get("selection_sha256"), "unexpected screen provenance")
    require(winner in CANDIDATES and set(summary["overall"]) == set(arms), "incorrect controls or candidates")
    require(set(examples) == set(cohorts) and all(set(v)==set(arms) for v in examples.values()), "missing examples")
    records = {d:{arm:ArmRecords(len(blocks), cells) for arm in arms}
               for d,(blocks,cells) in cohorts.items()}
    cell_idx = {d:{c:i for i,c in enumerate(cells)} for d,(_,cells) in cohorts.items()}
    rows = paid = replayed = replay_cost = matched_prefixes = 0
    keys = lambda r: (r["domain"], int(r["block"]), r["family"], float(r["width"]), int(r["budget"]))
    with gzip.open(raw, "rt") as stream:
        for (domain,b,f,w,n), group in groupby(csv.DictReader(stream), key=keys):
            group = list(group)
            paired = {r["arm"]:r for r in group}
            require(set(paired) == set(arms) and len(group) == len(arms), "incomplete paired case")
            blocks, cells = cohorts[domain]
            require(0 <= b < len(blocks), "invalid block ID")
            cell = f,w,n
            idx = b*len(cells) + cell_idx[domain][cell]
            pref = parse_prefixes(paired[PARENT])
            for arm,r in paired.items():
                block = blocks[b]
                records[domain][arm].record(idx,r,block,cell,pref)
                require(r["physical"] == paired[BASE]["physical"] and r["scout_sha256"] == paired[BASE]["scout_sha256"]
                        and r["scout_gap"] == paired[BASE]["scout_gap"], "cost or common scout differs")
                rows += 1
                paid += int(r["physical"])
                matched_prefixes += arm in CANDIDATES
                if b == 0 and cell == cells[0]:
                    ex = examples[domain][arm]
                    require((ex["block"],ex["family"],ex["width"],ex["budget"]) == (b,f,w,n),
                            "example identity mismatch")
                    pts = b"".join(old.PAIR.pack(*xy) for xy in ex["evaluations"])
                    require(hashlib.sha256(pts).hexdigest() == ex["evaluations_sha256"] == r["evaluations_sha256"]
                            and ex["trace_sha256"] == r["trace_sha256"], "example data mismatch")
                    if arm != BASE:
                        kern = relief if arm == PARENT else solver
                        _, limits, _, _ = cases.make_case(block,f,w)
                        require(kern.trace_digest(arm,limits,n,ex["decisions"]) == r["trace_sha256"] and
                                pts == b"".join(old.PAIR.pack(*event[-2:]) for event in ex["decisions"]),
                                "example decision trace mismatch")
                if b in (0, len(blocks)-1) and (b == 0 and cell == cells[0] or arm in (*CONTROLS, winner)):
                    replay_cost += replay(r, block, cell)
                    replayed += 1
    scores, sizes = {}, {}
    for d, table in records.items():
        blocks, cells = cohorts[d]
        ids = range(len(blocks)*len(cells))
        sizes[d] = len(ids)
        scores[d] = {}
        for arm, rec in table.items():
            require(all(rec.calls), "missing scored rows")
            scores[d][arm] = rec.compare_metrics(ids, summary["domains"][d][arm], arm in CANDIDATES)
            for f in {c[0] for c in cells}:
                indices = [i for i in ids if cells[i % len(cells)][0] == f]
                rec.compare_metrics(indices, summary["families"][f][arm], arm in CANDIDATES)
            for j,(f,w,n) in enumerate(cells):
                rec.compare_metrics(range(j,len(ids),len(cells)), summary["cells"][f"{f}/{w}/{n}"][arm], arm in CANDIDATES)
    total = sum(sizes.values())
    for arm in arms:
        for key in scores[next(iter(scores))][arm]:
            values = [m[arm][key] for m in scores.values()]
            v = sum(values) if key == "rows" or key.endswith("_hits") else sum(
                scores[d][arm][key]*sizes[d] for d in sizes)/total
            require(math.isclose(v, summary["overall"][arm][key], abs_tol=1e-13), f"overall mismatch: {key}")
    require(total*len(arms) == rows == summary["rows"] and paid == summary["paid_objective_calls"],
            "incorrect row or callback totals")
    require(summary["exact_prefix_checks"] == matched_prefixes and summary["blocks"] == total//16
            and summary["paired_cost_mismatches"] == {a:0 for a in arms if a!=BASE}, "incorrect audit counts")
    out = dict(stage=stage, winner=winner, rows=rows, paid_objective_calls=paid, checked_prefixes=matched_prefixes,
               matched_cost_pairs=total, witness_replays=replayed, witness_calls=replay_cost,
               summary_sha256=old.file_hash(sp), raw_sha256=summary["raw_sha256"], blocks_sha256=summary["blocks_sha256"],
               examples_sha256=summary["examples_sha256"], source_sha256=hashes)
    if stage == "screen":
        ranked, eligible = ranking(scores)
        require(eligible == summary["eligible"], "incorrect eligible set")
        require(ranked == summary["ranked"] and ranked[0] == winner and summary["fallback"] == (not eligible),
                "incorrect candidate rank or fallback flag")
        signatures = {}
        for a in CANDIDATES:
            h = hashlib.sha256()
            for d in cohorts:
                h.update(records[d][a].eval_hashes)
            signatures.setdefault(h.hexdigest(), []).append(a)
        out.update(eligible=eligible, fallback=not eligible, ranked=ranked,
                   distinct_paid_trajectory_sets=len(signatures),
                   identical_trajectory_groups=[g for g in signatures.values() if len(g)>1])
    else:
        domain, = cohorts
        table = records[domain]
        paired = {ref:compare_bootstrap(table[winner],table[ref],len(cohorts[domain][1]),summary["paired"][ref])
                  for ref in CONTROLS}
        core = (paired[BASE]["primary"]["ci95"][0] > 0 and paired[BASE]["strict"]["ci95"][0] > 0 and
                400*(scores[domain][winner]["primary_hits"]-scores[domain][PARENT]["primary_hits"]) >= -total)
        joint = core and paired[PARENT]["strict"]["ci95"][0] > 0
        checks = dict(equal_cost_each_pair=True, primary_positive_vs_legacy=paired[BASE]["primary"]["gain"]>0,
                      primary_lower_positive_vs_legacy=paired[BASE]["primary"]["ci95"][0]>0,
                      primary_within_quarter_point_of_parent=400*(scores[domain][winner]["primary_hits"] -
                                                                  scores[domain][PARENT]["primary_hits"]) >= -total,
                      strict_positive_vs_legacy=paired[BASE]["strict"]["gain"]>0,
                      strict_lower_positive_vs_legacy=paired[BASE]["strict"]["ci95"][0]>0)
        require(summary["legacy_gate"] == dict(checks=checks,passed=core), "wrong legacy gate")
        checks.update(strict_positive_vs_parent=paired[PARENT]["strict"]["gain"]>0,
                      strict_lower_positive_vs_parent=paired[PARENT]["strict"]["ci95"][0]>0)
        require(summary["gate"] == dict(checks=checks,passed=joint), "wrong joint gate")
        cells = cohorts[domain][1]
        original = table[PARENT]
        selected = table[winner]
        by_family = {}
        for fam in {c[0] for c in cells}:
            ids = [i for i in range(total) if cells[i%len(cells)][0] == fam]
            by_family[fam] = dict(
                primary_vs_parent=sum(int(selected.gaps[i] <= .01) - int(original.gaps[i] <= .01) for i in ids),
                strict_vs_parent=sum(int(selected.gaps[i] <= .001) - int(original.gaps[i] <= .001) for i in ids),
                parent_coarse_only=sum(.001 < original.gaps[i] <= .01 for i in ids),
                parent_coarse_only_turned_strict=sum(.001 < original.gaps[i] <= .01 and selected.gaps[i] <= .001 for i in ids),
                parent_strict_lost=sum(original.gaps[i] <= .001 and selected.gaps[i] > .001 for i in ids),
                changed_paid_trajectories=sum(selected.eval_hashes[32*i:32*i+32] != original.eval_hashes[32*i:32*i+32]
                                              for i in ids))
        out.update(paired=paired, legacy_gate=core, joint_gate=joint, winner_scores=scores[domain][winner],
                   family_diagnostics=by_family)
    return out, (winner, old.file_hash(sp))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("screen", type=Path)
    cli.add_argument("confirm", type=Path, nargs="?")
    cli.add_argument("transfer", type=Path, nargs="?")
    cli.add_argument("--write", type=Path, help="create a new verified JSON report")
    args = cli.parse_args()
    seen = historical_centers()
    initial = len(seen)
    reports, locked = [], None
    for stage in DESIGN:
        directory = getattr(args, stage)
        if directory is not None:
            report, chosen = audit_stage(stage,directory,seen,locked)
            reports.append(report)
            if stage == "screen":
                locked = chosen
    result = dict(python=platform.python_version(), platform=platform.platform(), prior_centers=initial,
                  new_centers=len(seen)-initial, stages=reports, verification_source_sha256=old.file_hash(Path(__file__)))
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        with args.write.open("x") as f:
            f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
