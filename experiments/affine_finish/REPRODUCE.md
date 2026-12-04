# Reproduce the affine finishing experiment

The parent is the previously released B−4 gate correction. This opt-in solver follows it up to the request for its last paid point. A private exception suspends that request before it reaches the objective. From the actual prefix and the native offer it chooses one position and calls the external objective once. It returns the earliest observed point with the lowest measured value.

```python
from experiments.affine_finish import run_locked

r = run_locked(lambda x: abs(x - 0.721), (-16, 16), 256, capture=True)
print(r["x"], r["fun"], r["physical"], r["replaced"])
print(r["decision"]["native"], r["decision"]["picked"])
```

The decision includes the bounds, budget, policy, B−4 parent choice and digest, full B−1 prefix digest, bracket, fitted apexes and chosen coordinate. The decision digest binds these fields. The trace digest binds the decision and the complete ordered external evaluation stream. With `capture=True`, `observations` holds that stream. A parent that exhausts representable proposals early returns its measured incumbent. The all-finite scalar and bounded-domain contract is inherited from the parent. [Numerical source](solver.py)

## Audit the released data

Use the repository root and a matching Linux x86-64 binary64 environment for bitwise reproduction. The recorded host used CPython 3.13.5 and glibc 2.43. Both the solvers and the auditors use the Python standard library.

```sh
set -eu
s=experiments/affine_finish
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/affine-finish-20261204
for stage in affine-a affine-b familiar; do
  curl --fail --location --retry 3 "$url/$stage.csv.gz" -o "$s/results/$stage/cases.csv.gz"
done
python3 -S -B "$s/verify.py" "$s/results"
python3 -S -B -m unittest -q experiments.affine_finish.test_finish
```

Each CSV row contains one matched case. Its five best coordinates and normalized gaps correspond to five independently paid optimizers. It also includes the best prefix coordinate, native last offer, actual last call, selected cutoff and local valley geometry. An empty bracket means the parent offered a last point without a strict interior incumbent valley. The last row of each block contains the hash of that block's parameters, ordered cells, decisions, solutions, actual costs, paid histories and available trace digests. The p12 legacy control exposes the paid history. The five full evaluation histories for the first case of each panel are available in its `example.json.gz`. Gzip members concatenate in numerical block order with a single CSV header.

The verifier re-scores the whole development ranking, checks sample calibration receipts, verifies all fresh center draws and repeats every fresh paired comparison at the block level, including the per-family and per-budget contrasts. It evaluates the recorded numerical solutions, checks the apex against an independent geometric calculation, and checks the best point after the final call. It replays all five full trajectories at regularly spaced blocks and at the first block exhibiting each observed family/switch/strict-outcome combination. Use `--replay-all` to replay every fresh block.

## Rerun the calibration and fresh trials

The development inputs are the [previous affine case table](https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/gate-correction-20261204/transfer.csv.gz) and the corresponding parameter manifest already in the repository. The development step pays for the parent once in every historical case and for every distinct additional one-call proposal. It emits a receipt for each block, the rows on which any configuration can change either target, and the per-configuration ranking. All historical cases enter the denominators.

```sh
set -eu
s=experiments/affine_finish
out=$(mktemp -d)
curl --location --fail --retry 3 https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/gate-correction-20261204/transfer.csv.gz -o "$out/previous-affine.csv.gz"
python3 -S -B "$s/develop.py" measure "$out/previous-affine.csv.gz" "$out/development" --workers 16
python3 -S -B "$s/develop.py" fit "$out/development"
cmp "$out/development/selection.json" "$s/results/development/selection.json"
for stage in affine-a affine-b; do
  python3 -S -B "$s/study.py" "$stage" "$out/$stage" --workers 8 --selection "$out/development/selection.json"
done
python3 -S -B "$s/study.py" familiar "$out/familiar" --workers 4 --selection "$out/development/selection.json"
python3 -S -B "$s/verify.py" "$out" --write "$out/verification.json"
```

The locked selection SHA-256 is `c6185afe545f9a8400d176a5a1ad4bb14acbf6b7d37f56f2063f300994912182`. The selection includes the calibration summary hash, which records the calibration worker count of 16. Fixed seeds and ordered 512-block shards determine the numerical records. A stage interrupted before completion can resume in the same directory with matching configuration and verified shard checksums. The [protocol](PROTOCOL.md) contains the comparisons and the three fresh sample sizes.

## Recreate the illustration

The illustrated bracket is the first cusp in panel A whose fitted point attains 0.001, whose parent and both fixed finishes miss, and whose original last offer falls inside the displayed interval. The curve between accepted samples is evaluated solely to draw the figure. These drawing calls are outside the scored experiment.

```sh
s=experiments/affine_finish
python3 -S -B "$s/plot.py" --extract "$s/results/affine-a/cases.csv.gz" --output /tmp/spiral-opt-affine-example.json
cmp /tmp/spiral-opt-affine-example.json "$s/results/illustrated-case.json"
python3 "$s/plot.py" --output /tmp/spiral-opt-affine-finish.png
```

Only the final plotting command uses Matplotlib.
