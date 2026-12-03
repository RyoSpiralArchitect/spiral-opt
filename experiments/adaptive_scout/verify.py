"""Independently check the archived pilot records and rerun the published uniform incumbent."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.adaptive_scout.solver import trace_digest
from experiments.strategy_sweep import panel
from spiral_refine_schedule import run_schedule

PAIR = struct.Struct(">dd")
ARMS = ("uniform", "coverage", "adaptive")


def verify(folder):
    summary = json.loads((folder/"summary.json").read_text())
    raw, exemplars = folder/"trials.csv.gz", folder/"exemplars.json.gz"
    for path, expected in [(raw, summary["raw_sha256"]), (exemplars, summary["exemplar_sha256"])]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"file digest mismatch: {path}")
    for name, expected in summary["sources_sha256"].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"source digest mismatch: {name}")

    with patch.dict(panel.SPLIT_SEEDS, adaptive_scout_pilot=202612046301):
        blocks = panel.make_blocks("adaptive_scout_pilot", 128)
    manifest = json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(manifest).hexdigest() != summary["blocks_sha256"]:
        raise ValueError("block manifest does not match independently regenerated prior-panel draws")
    with gzip.open(raw, "rt") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {}
    totals, hits, strict = Counter(), Counter(), Counter()
    baseline_calls = 0
    for row in rows:
        block, budget, width = int(row["block"]), int(row["budget"]), float(row["width"])
        family, arm = row["family"], row["arm"]
        key = (block, family, width, budget, arm)
        physical = int(row["physical"])
        if (key in lookup or row["error"] or physical != int(row["logical"]) or physical > budget
                or physical != sum(int(row[k]) for k in ("scout_calls", "infill_calls", "refinement_calls"))):
            raise ValueError(f"invalid row {key}")
        lookup[key] = row
        totals[arm] += physical
        hits[arm] += float(row["gap"]) <= 0.01
        strict[arm] += float(row["gap"]) <= 0.001
        if arm == "uniform":
            objective = panel.make_objective(blocks[block], family, width)
            h = hashlib.sha256()
            calls = 0

            def counted(x):
                nonlocal calls
                calls += 1
                y = objective(x)
                h.update(PAIR.pack(x, y))
                return y

            r = run_schedule("p12-interleave", counted, panel.BOUNDS, budget)
            if (r["physical"] != calls or calls != physical or h.hexdigest() != row["evaluations_sha256"]
                    or PAIR.pack(r["x"], r["fun"]) != PAIR.pack(float(row["x"]), float(row["fun"]))):
                raise ValueError(f"incumbent differs for {key}")
            baseline_calls += calls
    if len(lookup) != 6144 or sum(totals.values()) != summary["paid_objective_calls"] or summary["errors"]:
        raise ValueError("unexpected dataset size, paid calls, or errors")
    for arm in ARMS:
        report = summary["overall"][arm]
        if (hits[arm], strict[arm]) != (report["primary_hits"], report["strict_hits"]):
            raise ValueError(f"target-rate mismatch: {arm}")

    with gzip.open(exemplars, "rt") as stream:
        examples = json.load(stream)
    labels = {"uniform_grid", "coarse_grid", "widest", "promising", "fallback_widest", "infill",
              "local_parabolic", "local_anchor_guard", "local_anchor_interleave"}
    for arm, ex in examples.items():
        events, case = ex["trace"], ex["case"]
        row = lookup[case["block"], case["family"], case["width"], case["budget"], arm]
        observations = [PAIR.pack(*e[-2:]) for e in events if e[0] in labels]
        if (len(observations) != int(row["physical"])
                or hashlib.sha256(b"".join(observations)).hexdigest() != row["evaluations_sha256"]
                or trace_digest(events) != row["trace_sha256"]):
            raise ValueError(f"exemplar digest mismatch: {arm}")

    deltas = defaultdict(Counter)
    for (b, f, w, n, arm), row in lookup.items():
        if arm != "uniform":
            ref = float(lookup[b, f, w, n, "uniform"]["gap"])
            for label, cutoff in (("primary", 0.01), ("strict", 0.001)):
                deltas[arm, label][b] += int(float(row["gap"]) <= cutoff) - int(ref <= cutoff)
    rng = random.Random(202612046302)
    draws = [[rng.randrange(128) for _ in range(128)] for _ in range(5000)]
    for (arm, label), by_block in deltas.items():
        sample = sorted(sum(by_block[b] for b in ids) / 2048 for ids in draws)
        q = []
        for probability in (0.025, 0.975):
            k = probability * 4999
            lo, hi = int(k), math.ceil(k)
            q.append(sample[lo]*(1-(k-lo)) + sample[hi]*(k-lo))
        saved = summary["paired_vs_uniform"][arm][label]
        if (sum(by_block.values()) / 2048 != saved["gain"] or
                any(abs(x-y) > 1e-14 for x, y in zip(q, saved["ci95"]))):
            raise ValueError(f"bootstrap mismatch: {arm}/{label}")
    return dict(verified_rows=len(rows), verified_incumbent_transcripts=2048, verified_exemplars=len(examples),
                independently_checked_paired_intervals=len(deltas), scored_calls=sum(totals.values()),
                audit_only_incumbent_calls=baseline_calls, primary_hits=hits, strict_hits=strict)


if __name__ == "__main__":
    result_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results")
    print(json.dumps(verify(result_dir), indent=2))
