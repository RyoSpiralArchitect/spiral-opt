"""Run the relief-based rules through the frozen paired allocation benchmark."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.allocation_sweep import relief, study


STAGES = {"screen": (512, 202612047201), "confirm": (2048, 202612047202),
          "transfer": (1024, 202612047203)}
BOOT_SEED = 202612047211
SOURCES = (*study.SOURCES, "experiments/allocation_sweep/relief.py",
           "experiments/allocation_sweep/relief_study.py")
measure_block = study.execute


def execute_relief(job):
    # Set both numerical functions in the worker, including on spawn-based hosts.
    with patch.multiple(study, run_rule=relief.run_rule, trace_digest=relief.trace_digest):
        return measure_block(job)


def run(stage, output, workers, selection):
    with patch.multiple(study, STAGES=STAGES, BOOT_SEED=BOOT_SEED, SOURCES=SOURCES,
                        RULES=relief.RULES, execute=execute_relief):
        study.run(stage, output, workers, selection)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=STAGES)
    cli.add_argument("output", type=Path)
    cli.add_argument("--selection", type=Path, help="locked relief screen summary for either holdout")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    run(args.stage, args.output, args.workers, args.selection)
