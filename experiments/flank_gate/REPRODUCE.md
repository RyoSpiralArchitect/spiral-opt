# Reproduce the final-call flank comparison

The released gate follows the native optimizer until the last call. For a strict interior minimum, it compares the steeper of the two adjacent secants with the outward secants. Take the published symmetric V proposal if either test succeeds.

- At least one of the first two exterior secants on either side agrees with the steep inner secant to a ratio of at least `1 - 2**-16`. Agreement is the smaller positive magnitude divided by the larger.
- The agreement of the first exterior secant on the opposite side is at most 0.75, and the larger of the first exterior slope shares is at most 0.49. A share is the positive exterior magnitude divided by the sum of that magnitude and the steep inner magnitude. A missing or non-rising exterior segment contributes zero.

Otherwise take the parent's offered point. An unavailable or already evaluated V apex also falls back to the native offer. The formula uses the complete binary64 thresholds in the [locked record](results/selection/selection.json). The decision records the policy, the B−4 choice, the paid prefix digest, the flank features and the one chosen coordinate.

```python
from experiments.flank_gate import run_locked

r = run_locked(lambda x: abs(x - 0.721), (-16, 16), 256, capture=True)
print(r["x"], r["fun"], r["physical"])
print(r["decision"]["native"], r["decision"]["picked"], r["trace_sha256"])
```

## Audit the published measurements

Run from the repository root with standard-library CPython. Bit-for-bit comparison of archived objectives with trigonometric functions used Linux x86-64, CPython 3.13.5 and glibc 2.43.

```sh
set -eu
s=experiments/flank_gate
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/flank-gate-20261204
for stage in affine-a affine-b familiar-a familiar-b; do
  curl --fail --location --retry 3 "$url/$stage.csv.gz" -o "$s/results/$stage/cases.csv.gz"
done
python3 -S -B "$s/verify.py" "$s/results" --write /tmp/flank-verification.json
cmp /tmp/flank-verification.json "$s/results/verification.json"
python3 -S -B -m unittest -q experiments.flank_gate.test_gate
```

The auditor checks the historical and fresh draws, every score and the ranking across 549,413 configurations. It replays sampled historical discrepancies, regenerates their features, checks the original 128-case balance, and evaluates every stored fresh solution against the original objective. It independently reconstructs the routing, success counts, per-block contrasts and all 99% intervals. Each interval uses the parameter center as its independent unit. Each sampled fresh block replays every public arm at all 16 cells, including the paid prefix, decision, trace and block digests. Samples include 17 regularly spaced blocks and the first instance of each family, vote, distinct-offer flag and strict change against either parent. Supply `--replay-all` to check every paid trajectory. The CLI also supports single-panel verification and assembling verification summaries generated on the same files.

### Read a case row

Each gzip contains the ordered CSV of 16 matched cases per parameter block. Width and budget are explicit. `prefix_best_x` is the earliest best point in the shared paid prefix. `native` and `v_last` are the competing final positions. An empty `v_last` duplicates `native`. `allow_v` is the predicate vote even when both offers coincide. Empty feature columns denote the absence of a strict interior valley. `cutoff` resolves the parent to fixed T2 or T4. Coordinates and gaps for fixed T2, fixed T4 and V are present in each row. They resolve both the native output and the gated output because the measurement driver checked actual physical trajectory identity for every case.

Numeric coordinate fields may refer to an equal value earlier in their row. `p`, `n` and `v` denote the prefix incumbent, native last position and V last position. `t2` and `t4` denote that arm's best coordinate, or its gap in a gap column. The last row of each block carries a SHA-256 binding parameters and ordered cells to decisions, all five solutions, costs and ordered paid and trace hashes. The first case of each panel includes all five raw histories in its `example.json.gz`. The per-panel summaries give all five marginal hit counts, matched rescues and losses, nonzero block counts and block-level intervals for each family and budget.

## Rerun development and the four frozen replications

```sh
set -eu
s=experiments/flank_gate
out=$(mktemp -d)
hist=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download
for stage in familiar affine-a affine-b; do
  curl -fL --retry 3 "$hist/affine-finish-20261204/$stage.csv.gz" -o "$out/old-$stage.csv.gz"
  python3 -S -B "$s/development.py" "$stage" "$out/old-$stage.csv.gz" "$out/development/$stage" --workers 4
done
curl -fL --retry 3 "$hist/gate-correction-20261204/confirm.csv.gz" -o "$out/old-confirm.csv.gz"
python3 -S -B "$s/development.py" expanded "$out/old-confirm.csv.gz" "$out/development/expanded" --workers 14
python3 -S -B "$s/fit.py" "$out/development" "$out/selection"
cmp "$s/results/selection/selection.json" "$out/selection/selection.json"
for stage in affine-a affine-b familiar-a familiar-b; do
  python3 -S -B "$s/study.py" "$stage" "$out/$stage" --workers 5 --selection "$out/selection/selection.json"
done
python3 -S -B "$s/verify.py" "$out" --write "$out/verification.json"
```

The locked selection SHA-256 is `24cface80e4d0378e4879556ea3c663819d61452796bd08fa1543658fb41ab52`. The three previous V panels already contained both endpoint outcomes. The additional historical familiar panel pays for the entire native trajectory and for each distinct alternative final coordinate. Candidates can change a target only on rows where those endpoints disagree. All cases enter the rates. Fresh measurements independently pay each arm's full budget. Shards cover 512 contiguous parameter blocks and can resume after an interruption with matching inputs and verified local receipts. [Protocol](PROTOCOL.md) · [Pre-confirmation lock](https://github.com/RyoSpiralArchitect/spiral-opt/commit/dbc0664bd034951ef739a31773dcf52d509b78a6)
