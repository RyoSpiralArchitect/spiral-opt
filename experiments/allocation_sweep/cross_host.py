"""Compare two runtime environments on the first and last paired block of each stage."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.allocation_sweep import verify
from experiments.refinement_sweep import cases
from spiral_refine_schedule import run_schedule


def sample_rows(series, blocks, cells, raw, winner):
    if series == "allocation":
        from experiments.allocation_sweep.solver import run_rule
    else:
        from experiments.allocation_sweep.relief import run_rule
    n = len(blocks)
    matched = Counter()
    differing_transcripts = Counter()
    identities = set()
    actual_calls = 0
    with gzip.open(raw, "rt") as stream:
        for row in csv.DictReader(stream):
            arm, b = row["arm"], int(row["block"])
            if b not in (0, n - 1) or arm not in (verify.CONTROL, winner):
                continue
            cell = (row["family"], float(row["width"]), int(row["budget"]))
            identity = (b, *cell, arm)
            verify.require(not row["error"] and identity not in identities and cell in cells, "invalid sampled row")
            identities.add(identity)
            family, width, budget = cell
            objective, bounds, minimum, scale = cases.make_case(blocks[b], family, width)
            digest = hashlib.sha256()
            calls = 0

            def counted(x):
                nonlocal calls
                y = objective(x)
                digest.update(verify.PAIR.pack(x, y))
                calls += 1
                return y

            if arm == verify.CONTROL:
                result = run_schedule(arm, counted, bounds, budget)
            else:
                result = run_rule(arm, counted, bounds, budget)
                matched["winner_decision_hash"] += result["trace_sha256"] == row["trace_sha256"]
            actual_calls += calls
            equal_digest = digest.hexdigest() == row["evaluations_sha256"]
            matched["paid_evaluation_hash"] += equal_digest
            if not equal_digest:
                differing_transcripts[family] += 1
            matched["physical_calls"] += calls == result["physical"] == int(row["physical"])
            old_end = verify.PAIR.pack(float(row["x"]), float(row["fun"]))
            matched["final_x_and_fun_binary64"] += verify.PAIR.pack(result["x"], result["fun"]) == old_end
            gap = max(0.0, (result["fun"] - minimum) / scale)
            for name, cutoff in verify.LEVELS:
                matched[name + "_attainment"] += (gap <= cutoff) == (float(row["gap"]) <= cutoff)

    expected_rows = 2 * 2 * len(cells)
    verify.require(len(identities) == expected_rows, "missing sampled cases")
    return dict(matches=dict(matched), different_paid_hash_by_family=dict(differing_transcripts),
                supplemental_calls=actual_calls)


def compare_stage(series, stage, directory):
    report_path = directory / "summary.json"
    summary = json.loads(report_path.read_text())
    n, seed = verify.SERIES[series][0][stage]
    blocks, native_hash, cells = verify.new_panel(stage, set(), verify.SERIES[series][0])
    raw = directory / "trials.csv.gz"
    verify.require(summary["stage"] == stage and summary["blocks"] == n and summary["panel_seed"] == seed and
                   summary["raw_sha256"] == verify.file_hash(raw), "summary or raw data mismatch")
    for source, expected in summary["source_sha256"].items():
        verify.require(verify.file_hash(ROOT / source) == expected, f"source differs: {source}")
    with gzip.open(directory / "blocks.json.gz", "rb") as stream:
        frozen_bytes = stream.read()
    verify.require(hashlib.sha256(frozen_bytes).hexdigest() == summary["blocks_sha256"],
                   "archived coefficients differ from the measurement panel")
    frozen = json.loads(frozen_bytes)
    verify.require(len(frozen) == n, "archived panel size mismatch")
    changed_fields = Counter()
    changed_blocks = 0
    for original, regenerated in zip(frozen, blocks):
        verify.require(original.keys() == regenerated.keys(), "coefficient names changed")
        differing = [k for k, value in original.items() if value != regenerated[k]]
        changed_fields.update(differing)
        changed_blocks += bool(differing)
    return dict(stage=stage, measurement_summary_sha256=verify.file_hash(report_path),
                measurement_platform=summary["platform"], measurement_python=summary["python"],
                measurement_blocks_sha256=summary["blocks_sha256"], comparison_blocks_sha256=native_hash,
                regenerated_panel_matches=native_hash == summary["blocks_sha256"],
                differing_parameter_blocks=changed_blocks, differing_fields=dict(changed_fields),
                sampled_blocks=[0, n-1], rows_per_replay=2*2*len(cells), winner_rows_per_replay=2*len(cells),
                native_parameters=sample_rows(series, blocks, cells, raw, summary["winner"]),
                frozen_parameters=sample_rows(series, frozen, cells, raw, summary["winner"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("allocation", type=Path, help="directory containing screen, confirm and transfer")
    parser.add_argument("--relief", action="store_true", help="also compare relief-{screen,confirm,transfer} in this directory")
    parser.add_argument("--write", type=Path, help="create a new supplementary JSON file")
    args = parser.parse_args()
    if args.write and args.write.exists():
        raise FileExistsError(args.write)
    out = dict(comparison_platform=platform.platform(), comparison_python=platform.python_version(),
               comparison_source_sha256=verify.file_hash(Path(__file__)),
               verifier_source_sha256=verify.file_hash(Path(verify.__file__)), series={})
    for series in (("allocation", "relief") if args.relief else ("allocation",)):
        prefix = "relief-" if series == "relief" else ""
        out["series"][series] = [compare_stage(series, stage, args.allocation / (prefix + stage))
                                 for stage in verify.SERIES[series][0]]
    text = json.dumps(out, indent=2) + "\n"
    if args.write:
        with args.write.open("x", encoding="utf-8") as target:
            target.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
