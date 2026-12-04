# Reproduce exterior plateau protection at 256 evaluations

The [protocol](PROTOCOL.md) and [full grid](geometry.py) precede extraction of the historical features. The [winning rule](lock.py) was published before drawing the new centers. The previous bilateral policy remains the first protection applied to a vetoed V. The public solver records the evidence for its additional decision.

```python
from experiments.plateau_finish import run_locked

result = run_locked(lambda x: abs(x - 0.72), (-16., 16.), 256, capture=True)
print(result["x"], result["fun"], result["physical"], result["trace_sha256"])
print(result["decision"]["final_offer"])
```

## Recount the published data

Run from the repository root. The reference Linux x86-64 setup used CPython 3.13.5 and glibc 2.43 for physical replay, with a second Python for NumPy, SciPy and Matplotlib. The [execution receipt](results/run.json) gives the exact versions. The new registries take approximately 4.4 GB on disk. Regenerating them checks all previous manifests and the disjointness of the two new panels.

```sh
set -eu
repo=$(pwd)
study=experiments/plateau_finish
py=python3.13
stats=/usr/bin/python3
out=$(mktemp -d)
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/plateau-finish-256-20261204
"$py" -S -B -m experiments.plateau_finish.prepare "$out"
for asset in confirm-a.bin.zst confirm-b.bin.zst historical-features.bin.zst; do
    curl -fL --retry 3 "$url/$asset" -o "$out/$asset"
done
(cd "$out" && sha256sum -c "$repo/$study/results/SHA256SUMS")
for p in confirm-a confirm-b; do zstd -q -dc "$out/$p.bin.zst" > "$out/$p.bin"; done
zstd -q -dc "$out/historical-features.bin.zst" > "$out/features.bin"
OPENBLAS_NUM_THREADS=1 "$stats" -B -m experiments.plateau_finish.audit_training "$out/features.bin" "$out/training-audit.json"
OPENBLAS_NUM_THREADS=1 "$stats" -B -m experiments.plateau_finish.analysis "$out"
"$py" -S -B -m experiments.plateau_finish.audit "$out"
"$py" -S -B -m experiments.plateau_finish.replay "$out" --workers 9
"$py" -S -B -m experiments.plateau_finish.residuals "$out" --workers 7
"$stats" -B -m experiments.plateau_finish.plot "$out"
for f in parameters training-audit confirm-a confirm-b audit-groups example-ids examples replay audit residuals; do
    cmp "$out/$f.json" "$study/results/$f.json"
done
```

Both widths from the same center are paired. Each A/B panel has its own 99% intervals and pass/fail decisions. The [independent recount](audit.py) reads the raw blocks with the standard library and verifies individual wins and losses, center-level second moments, margins, exact preservation, examples and replay group IDs. The [diagnostic](residuals.py) separately reruns the public optimizer on every strict linear opportunity left by the bilateral incumbent. It verifies the final hit, the extra V decision and why the selected plateau rule admitted or declined each case.

## Regenerate the paid cases

Build on GNU/Linux with GCC, GNU objcopy, OpenMP and OpenSSL 3. The runner includes the previously published physical case and adds the new evidence and choice. All six arms have a common 255-evaluation prefix and at most two distinct final coordinates.

```sh
"$py" -S -B -m experiments.plateau_finish.build "$out/measure"
for w in 16 13; do
    for p in confirm-a confirm-b; do
        "$out/measure" "$p" "$out/$p.params" "$out/$p.rebuilt" 0 20971520 "$w"
        cmp "$out/$p.rebuilt" "$out/$p.bin"
    done
done
"$py" -S -B -m unittest -q experiments.plateau_finish.test_plateau experiments.bilateral_finish.test_bilateral experiments.veto_finish.test_veto experiments.local_ripple.test_local
```

## Rebuild the historical feature and score tables

The preceding bilateral release supplies the two historical panels. Extract physically replays both the incumbent and the symmetric V on every eligible disagreement and verifies the stored case code. The fit scores all candidate masks. The separate audit recomputes the scores with independent array predicates and checks the recovered flag, coordinates of the record (center and cell) and paid-prefix hash of all 18,368 historical residual cases.

```sh
old=$(mktemp -d)
fit=$(mktemp -d)
previous=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/bilateral-finish-256-20261204
"$py" -S -B -m experiments.bilateral_finish.prepare "$old"
for p in confirm-a confirm-b; do
    curl -fL --retry 3 "$previous/$p.bin.zst" -o "$old/$p.bin.zst"
    zstd -q -dc "$old/$p.bin.zst" > "$old/$p.bin"
done
"$py" -S -B -m experiments.plateau_finish.extract "$old" "$fit" --workers 12
OPENBLAS_NUM_THREADS=1 "$stats" -B -m experiments.plateau_finish.training "$fit"
for f in extraction.json scores.csv.gz historical-residuals.csv.gz selection.json; do
    cmp "$fit/$f" "$study/results/training/$f"
done
cmp "$fit/features.bin" "$out/features.bin"
```

## Files and commitments

Each panel is a stream of 327,680 groups of 64 centers, 464 bytes per group. For each center the six cells are linear, quadratic and ripple, each at widths 0.015 and 0.06. For each group:

* Bytes 0–383 are the old bilateral case bytes in center and then cell order. Bits 0–1 and 2–3 give the native and V categories (0 misses both targets, 1 succeeds at 0.01, 2 succeeds also at 0.001). Bits 4, 5, 6 and 7 give distinct endpoints, the curvature V vote, the previous veto and bilateral protection.
* Bytes 384–431 give the new plateau-protection bits in the same order, low bit first in each byte. Bytes 432–463 give the group SHA-256. These bytes preserve both old and new scores even when different coordinates yield the same category.
* The center digest starts with ASCII `spiral-opt/plateau/center/v1` and a zero byte, the binary selection SHA-256, the panel name and a zero byte, the center index as little-endian uint64 and the 13 little-endian binary64 parameters. Append each [previous full case ledger](../bilateral_finish/REPRODUCE.md), one new decision byte, then 102 big-endian binary64 features for every veto that the bilateral incumbent declined to override. All paid objective values, coordinates and branch evidence enter the commitment.
* The group digest uses the same header format with `spiral-opt/plateau/group/v1` and the first center index. Append the 64 ordered center digests.
* Each historical feature row is 855 bytes. Its header uses Python struct `<BIBB32s` for panel index, center, cell, preceding code and SHA-256 of the 255 paid pairs. Then come 102 little-endian doubles, six rows of 17 in the order returned by [the geometry function](geometry.py). Each contains the plateau-origin height, four model residuals, six maximum normalized slopes and six spans in V half-widths. A missing measurement uses −1.
