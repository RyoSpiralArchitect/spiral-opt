# Reproduce the bilateral 256-call experiment

The public solver is in `experiments.bilateral_finish`. The [candidate grid](geometry.py), [registered criteria](PROTOCOL.md) and [locked selection](lock.py) define the experiment. The solver uses only its ordered, paid observations and the existing final proposals.

```python
from experiments.bilateral_finish import run_locked

result = run_locked(lambda x: abs(x - 0.72), (-16., 16.), 256, capture=True)
print(result["x"], result["fun"], result["physical"], result["trace_sha256"])
print(result["decision"]["final_offer"])
```

## Redraw the centers and score the released records

Run from the repository root. The reference machine used x86-64 Linux, glibc 2.43, CPython 3.13.5 for physical replay and a separate Python with NumPy, SciPy and Matplotlib for analysis and plotting. For a byte-identical physical replay use the versions in the [execution record](results/run.json). The two archives together are about 28 MB. Redrawing the historical registry verifies the source manifests before creating the two new parameter files.

```sh
set -eu
repo=$(pwd)
study=experiments/bilateral_finish
py=python3.13
stats=/usr/bin/python3
out=$(mktemp -d)
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/bilateral-finish-256-20261204
"$py" -S -B -m experiments.bilateral_finish.prepare "$out"
for p in confirm-a confirm-b; do
    curl -fL --retry 3 "$url/$p.bin.zst" -o "$out/$p.bin.zst"
done
(cd "$out" && sha256sum -c "$repo/$study/results/SHA256SUMS")
for p in confirm-a confirm-b; do zstd -q -dc "$out/$p.bin.zst" > "$out/$p.bin"; done
OPENBLAS_NUM_THREADS=1 "$stats" -B -m experiments.bilateral_finish.analysis "$out"
"$py" -S -B -m experiments.bilateral_finish.audit "$out"
"$py" -S -B -m experiments.bilateral_finish.replay "$out" --workers 9
OPENBLAS_NUM_THREADS=1 "$stats" -B -m experiments.bilateral_finish.audit_training "$out/training-audit.json"
"$stats" -B -m experiments.bilateral_finish.plot "$out"
for f in confirm-a confirm-b parameters training-audit audit-groups example-ids examples replay audit illustrations; do
    cmp "$out/$f.json" "$study/results/$f.json"
done
```

The two widths share a center and always stay in the same statistical unit. The [analysis](analysis.py) computes signed success differences and the 95% retention margins. The [independent recount](audit.py) uses only the standard library. It verifies wins, losses, gains, squared center differences, 99% intervals, the groups selected for replay and the exact-count tests. The [callback replay](replay.py) runs all five optimizers separately at all six cells of every selected center and reconstructs each full group commitment. The [examples](results/examples.json) use the chronologically first event per cell and direction. Both the first and last groups for each event enter the replay.

## Physically regenerate both runs

Build on GNU/Linux with GCC 15.2, GNU objcopy, OpenMP and OpenSSL 3. The build verifies the three archived selection locks. The physical fork computes the shared 255 calls, the native endpoint and the V endpoint when its coordinate differs. Each of the five solvers receives its own 256 ordered observations. The two runs used different thread counts.

```sh
"$py" -S -B -m experiments.bilateral_finish.build "$out/measure"
for w in 16 13; do
    for p in confirm-a confirm-b; do
        "$out/measure" "$p" "$out/$p.params" "$out/$p.rebuilt" 0 10485760 "$w"
        cmp "$out/$p.rebuilt" "$out/$p.bin"
    done
done
"$py" -S -B -m unittest -q experiments.bilateral_finish.test_bilateral experiments.veto_finish.test_veto experiments.local_ripple.test_local
```

## Repeat the historical sweep

Only four archives from the immediately preceding release contribute. Their summaries and the full historical manifest are in the predecessor tree. The extraction scans both uncompressed familiar tables and both shape tables, verifies their SHA-256 digests, physically replays every hit disagreement and writes a deterministic feature table. The fitting pass scores all 13,421 candidates and the selection audit computes every score again from the features with a different implementation.

```sh
old=$(mktemp -d)
fit=$(mktemp -d)
previous=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/veto-finish-256-20261204
"$py" -S -B -m experiments.veto_finish.prepare "$old"
for p in familiar-a familiar-b shape-a shape-b; do
    curl -fL --retry 3 "$previous/$p.bin.zst" -o "$old/$p.bin.zst"
    zstd -q -dc "$old/$p.bin.zst" > "$old/$p.bin"
done
"$py" -S -B -m experiments.bilateral_finish.training "$fit" --extract "$old"
for f in features.csv.gz scores.csv.gz historical-linear.json selection.json; do
    cmp "$fit/$f" "$study/results/training/$f"
done
```

## Binary format

Each panel contains 163,840 successive groups of 64 centers, 416 bytes per group. The first 384 bytes contain the six case bytes of each center in [registered order](design.py). The last 32 bytes contain the group SHA-256. Parameter records are 13 little-endian binary64 values per center.

* Bits 0–1 encode the native success category and bits 2–3 encode the V category. Category 0 misses both targets, 1 hits 0.01 only, and 2 hits 0.001 as well. The score uses the best value in all 256 calls.
* Bit 4 marks distinct final coordinates, bit 5 the curvature rule's vote for the V, bit 6 the previous veto and bit 7 this rule's protection. A veto requires a distinct V reopened by the curvature rule. Protection requires a veto.
* The center SHA-256 begins with ASCII `spiral-opt/bilateral/center/v1` and a zero byte, the 32 binary bytes of the selection SHA-256, the panel name and a zero byte, the absolute zero-based center index as uint64 little-endian, and the 104 parameter bytes.
* For each of six cells append the native 256 ordered pairs and the V endpoint pair (even when shared). Each coordinate and value is binary64 big-endian. Append six bytes for the case code, cutoff, valley count, height vote, curvature checked, curvature reopened. Append four curvature doubles when checked, six veto doubles for a distinct reopened V, and the sixteen [bilateral agreements](geometry.py) whenever the veto fires, all big-endian.
* The group SHA-256 begins with the same header format using `spiral-opt/bilateral/group/v1` and the absolute index of the first center, followed by the 64 center digests in chronological order. Every paid value and decision feature contributes to its group commitment.
