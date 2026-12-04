# Reproduce the observation-based corrections at B−4

Run commands from the repository root on Linux with Python 3.13.5. The solvers, experiment and fresh-panel verifier use the standard library. Exact numerical replay uses the host's binary64 system math functions. The independent exhaustive development check additionally uses NumPy (2.3.5 in the archived run).

## Use the locked optimizer

```python
from experiments.gate_correction import run_locked

result = run_locked(lambda x: (x - 0.7)**2, (-16, 16), 256)
print(result["x"], result["fun"], result["physical"], result["chosen_cutoff"])
```

The last field is 2 or 4. The solver returns the best point it actually evaluated. The decision at B−4 uses the paid observations up to that point. The result includes the observed features, a hash of that prefix and hashes of the decision and chosen branch. With `capture=True` it also returns the action and paid point for every evaluation. [Frozen candidate and thresholds](results/LOCK.md)

## Verify the published measurements

The repository contains both complete parameter manifests, the summaries, one full six-solver example per panel, and the development records. Download the two compressed case tables from the [data release](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/gate-correction-20261204).

```sh
set -eu
s=experiments/gate_correction
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/gate-correction-20261204
for stage in confirm transfer; do
  curl --location --fail --retry 3 "$url/$stage.csv.gz" -o "$s/results/$stage/cases.csv.gz"
done
python3 -S -B "$s/verify.py" "$s/results"
python3 -S -B -m unittest -q experiments.gate_correction.test_solver
```

Each CSV row identifies one block, family, width and budget. It stores the eight observation features that determine both decisions, the two decisions, each fixed control's best point and value, and the independently measured normalized gaps of all six arms. The last of each block's 16 rows contains a SHA-256 commitment covering the block parameters, cell order, choices, every paid evaluation sequence, returned points, gaps and actual costs. It includes the action traces of the five solvers that expose one. The legacy p12 control exposes its paid points and values. The [measurement source](study.py) specifies the byte layout. The CSV uses concatenated gzip members with a single header, readable in order by Python or GNU gzip.

The verifier regenerates the parameter draws, checks the centers against each other and every historical center, executes both decision predicates on every row, evaluates every recorded fixed solution, checks the two chosen outcomes, and recomputes the totals and confidence intervals from paired 16-case blocks. It replays all six solvers at 17 regularly spaced blocks per panel plus the first block containing each observed correction/outcome combination. Replaying these complete blocks also checks both stored full examples byte for byte. Pass `--replay-all` to verify every block commitment against six freshly paid executions.

## Regenerate the frozen search

The archive contains every historical case with a T2/T4 disagreement at either target. All other historical cases have zero effect on every rule comparison and are included in the denominators. The standard-library fit uses Pareto dominance to reduce the number of joint rankings. The NumPy verifier reconstructs both effects directly from row sets and compares all 106,151,809 original pairs, including duplicates.

```sh
set -eu
s=experiments/gate_correction
out=$(mktemp -d)
python3 -S -B "$s/fit.py" fit "$s/results/development/differences.csv.gz" "$out/development"
cmp "$out/development/frontier.csv.gz" "$s/results/development/frontier.csv.gz"
cmp "$out/development/selection.json" "$s/results/development/selection.json"
python3 -B "$s/verify_search.py"
```

To regenerate the difference table, download the two preceding geometry follow-up CSVs. The inputs from the three earlier panels are the already published, hash-checked discordance table of that follow-up. To include the three original raw tables, follow the [earlier download instructions](../gate_sweep/REPRODUCE.md) and add `--first-cases experiments/gate_sweep/results` to the last command below.

```sh
set -eu
s=experiments/gate_correction
past=$(mktemp -d)
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/gate-sweep-20261204
for stage in confirm transfer; do
  mkdir "$past/$stage"
  curl --location --fail --retry 3 "$url/geometry-$stage.csv.gz" -o "$past/$stage/cases.csv.gz"
done
python3 -B "$s/verify_search.py" --history "$past"
```

## Rerun both independent panels

The premeasurement lock is `d33ef86bae11b4331d68af2ff8acac7dd693e06265cbe84d5e57e35c48809ce0`. The [protocol](PROTOCOL.md) gives the thresholds, eligibility criteria and prospective sample-size amendment. Use new output paths for a new experiment. A stage interrupted before completion can resume with the same command in its own output directory. Completed parts contain 512 consecutive blocks and are checked against source, selection, seed and file hashes before reuse. Statistical summaries count each block once.

```sh
set -eu
s=experiments/gate_correction
out=$(mktemp -d)
python3 -S -B "$s/study.py" confirm "$out/confirm" --workers 15
python3 -S -B "$s/study.py" transfer "$out/transfer" --workers 5
python3 -S -B "$s/verify.py" "$out" --write "$out/verification.json"
```

With Matplotlib installed, regenerate the [comparison figure](results/comparison.png) with `python3 experiments/gate_correction/plot.py`.

Worker counts affect elapsed time and are recorded in the metadata. The released case tables and block commitments have an order fixed by the seed and the listed cells.
