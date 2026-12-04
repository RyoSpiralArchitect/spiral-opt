# Reproduce the local-curvature finish

The optional Python solver chooses a final coordinate from its own paid observations. At 256 calls it may reopen the symmetric V proposal when the exterior-height gate declines it, the existing gate counts three separated valleys, and the maximum normalized local curvature reaches 64. The usual endpoint guard replaces an unavailable or already evaluated proposal with the parent's offer. At 512 it follows the three-valley policy. Other supported budgets use the exterior-height policy. The experiment measures 256 and 512. The public entry point only requires the Python standard library.

```python
from experiments.local_ripple import run_locked

result = run_locked(lambda x: abs(x - 0.72), (-16., 16.), 256, capture=True)
print(result["x"], result["fun"], result["physical"])
print(result["decision"]["valley"], result["decision_sha256"], result["trace_sha256"])
```

## Reconstruct the data and every registered comparison

Run at the repository root on Linux x86-64. The reference environment used CPython 3.13.5, glibc 2.43, GNU binutils, GCC 15.2 with OpenMP and the OpenSSL 3 runtime. The vectorized statistics used CPython 3.14.4, NumPy 2.5.2 and SciPy 1.18.0. Select the matching interpreters for bitwise reproduction. Download about 263 MiB of compressed data. The complete parameter history is reconstructed from the registered seeds and checked against historical SHA-256 digests.

```sh
set -eu
s=experiments/local_ripple
repo=$(pwd)
out=$(mktemp -d)
py=python3.13
stats=/usr/bin/python3
panels='familiar-a familiar-b affine-a affine-b smooth-a smooth-b'
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/local-ripple-256-20261204

"$py" -S -B -m experiments.local_ripple.prepare "$out"
for name in $panels; do
    curl -fL --retry 3 "$url/$name.bin.zst" -o "$out/$name.bin.zst"
done
(cd "$out" && sha256sum -c "$repo/$s/results/SHA256SUMS")
for name in $panels; do
    zstd -q -dc "$out/$name.bin.zst" > "$out/$name.bin"
done

OPENBLAS_NUM_THREADS=1 "$stats" -B -m experiments.local_ripple.analysis "$out"
"$py" -S -B -m experiments.local_ripple.audit "$out"
"$py" -S -B -m experiments.local_ripple.replay "$out" --workers 6
for name in parameters $panels audit audit-blocks replay example-ids examples; do
    cmp "$out/$name.json" "$s/results/$name.json"
done
```

The target is the best actually paid objective value minus the reference minimum, divided by the case's scale. A hit has a normalized gap of at most 0.001 or 0.01. Each independent center is one statistical unit, with all its selected cells kept together. Paired 99% intervals use the sample variance of signed per-center differences. The separate 90% and 99% recovery tests use the per-center difference of gains against a common reference, retaining their covariance. For the smooth control, a harm event means losing at least one reference hit on either width at the same center. Each panel reports its own exact one-sided 99% binomial bound. See the [registered tests](PROTOCOL.md) and the [independent recount](results/audit.json).

## Repeat the physical measurements

The build uses the previous study's scalar kernel and checks the immutable development selection. The case generator, physically measured common prefix, T2/T4 tails and possible distinct V evaluation are shared. At most one V endpoint evaluation is needed per comparison fork. Each of the eight solver arms has its own original budget. Per-arm nominal counts and the actual shared physical counts appear separately in the [run receipt](results/run.json).

```sh
"$py" -S -B -m experiments.local_ripple.build "$out/measure"
for name in $panels; do
    domain=${name%-*}
    n=524288
    if [ "$domain" = familiar ]; then n=2621440; fi
    for workers in 18 15; do
        "$out/measure" "$domain" "$out/$name.params" "$out/$name.rebuilt" 0 "$n" "$workers"
        cmp "$out/$name.rebuilt" "$out/$name.bin"
    done
done
"$py" -S -B -m unittest -q experiments.local_ripple.test_local \
    experiments.budget_three_valleys.test_budget experiments.three_valleys.test_three_valleys \
    experiments.flank_height.test_height experiments.flank_gate.test_gate \
    experiments.affine_finish.test_finish experiments.gate_correction.test_solver
```

The compressed files use Zstandard level 3 with one thread, equivalent to `zstd -q -3 -T1 -c panel.bin > panel.bin.zst`. The published digests refer to the original archives. Compare regenerated uncompressed records with the downloaded uncompressed records to avoid dependence on compressor versions.

## Raw records and individual traces

Each center contains a three-byte record for every family, width and budget, in [cell order](../three_valleys/design.py), followed by a 32-byte SHA-256. The first two bytes encode a little-endian word. Bits 0–5 are the three two-bit success categories for T2, T4 and V. Values 0, 1 and 2 mean neither target, coarse only and both targets, respectively. Bit 6 selects the native four-call tail. Bits 7, 8 and 9 are the height vote, the three-valley vote and a distinct V endpoint. Bit 10 is the local solver's final V vote. Bits 11–12 identify which locked rule atoms fired, with only bit 11 in use for this winner. Bit 13 indicates local features were computed. The third byte records the existing valley count. A V vote changes a paid coordinate only when bit 9 is also set and the reference policy selects the other endpoint.

The block hash starts with ASCII `spiral-opt/local-ripple/block/v1` and a zero byte, the 32-byte binary [selection SHA-256](lock.py), the ASCII domain and a zero byte, a little-endian uint64 center index, and its 13 parameter doubles in little-endian order. For each cell append the previous study's complete [physical case ledger](../three_valleys/REPRODUCE.md), the new three-byte record and, if bit 13 is set, four big-endian binary64 features in [metric order](geometry.py). The ordered paid point pairs are also big-endian binary64. Continuous decision evidence can be reconstructed from the registered parameters and checked against that hash. To examine a single center, write the physical histories from both implementations and compare the bytes.

```sh
"$py" -S -B -m experiments.local_ripple.replay "$out" --one familiar-a 808 --witness "$out/python.witness"
"$out/measure" familiar "$out/familiar-a.params" "$out/one.bin" 808 1 1 "$out/native.witness"
cmp "$out/python.witness" "$out/native.witness"
```

## Reproduce the 2,020-rule historical sweep

The [features](results/training/features.csv.gz) are restricted to cases on which any policy could affect a hit at either target. Every other case has a paired difference of zero for every candidate, including cases in which coordinates move without changing a hit. The references for training are the two previous campaigns. Their centers are disjoint from the six new confirmation panels.

```sh
mkdir -p "$out/development"
cp "$s/results/training/features.csv.gz" "$out/development/"
"$py" -S -B -m experiments.local_ripple.training "$out/development"
cmp "$out/development/scores.csv.gz" "$s/results/training/scores.csv.gz"
cmp "$out/development/selection.json" "$s/results/training/selection.json"
"$stats" -B -m experiments.local_ripple.audit_selection "$out/selection-audit.json"
cmp "$out/selection-audit.json" "$s/results/selection-audit.json"
```

To regenerate the features as well, use the earlier [three-valley](../three_valleys/REPRODUCE.md) and [512-only](../budget_three_valleys/REPRODUCE.md) instructions to rebuild the two directories containing the six corresponding `.bin` and `.params` files each. With those directory names assigned to `three_data` and `budget_data`, run the command below. The extractor checks all 24 historical file hashes and replays the paid prefix of every eligible 256-call disagreement.

```sh
"$py" -S -B -m experiments.local_ripple.training "$out/rebuilt-development" --extract "$three_data" "$budget_data"
for file in features.csv.gz scores.csv.gz selection.json; do
    cmp "$out/rebuilt-development/$file" "$s/results/training/$file"
done
```

The [representative successes and losses](results/examples.json) give the coordinates, continuous features, gaps and digests of the earliest eligible A-panel case in each direction. The comparison figure is regenerated with `python3 experiments/local_ripple/plot.py` in an environment with Matplotlib.
