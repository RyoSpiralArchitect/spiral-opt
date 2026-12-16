# Reproduce the off-position return

Run from the root of spiral-opt with assertions enabled. The solver uses only the Python standard library. The following example is historical A, center 63120, slot 30. The known depth is used for scoring after each run.

```python
from experiments.offset_v import minimize, run
from experiments.offset_v.test_offset_v import OFFSET, objective

fn, phase, depth = objective(OFFSET)
for key in ("parent", "improved", "unimproved", "selected"):
    r = run(key, fn, (-16., 16.), phase=phase, capture=True)
    assert r["physical"] == r["logical"] == len(r["observations"]) == 256
    print(key, r["decision"]["changed"], r["fun"] + depth, r["trace_sha256"])
print(minimize(fn, (-16., 16.), phase=phase)["fun"] + depth)
```

The parent is turnback 1478. `selected` is read from the [development lock](results/selection.json). Only `minimize` reads [adoption.json](results/adoption.json). The additional slope table is a separate experiment, accessible as `experiments.offset_v.transfer.run("union", fn, bounds)`. It never enters the main solver. The package defaults outside these experiments are unchanged.

## Recover the results from public data

Use GNU tar, zstd, Coreutils, Python with NumPy and either Python 3.14's zstd reader or the `zstandard` module. This path does not require the original native executable, previous release assets or hundreds of millions of historical centers. Set the number of BLAS threads to one. The independent audit reconstructs grade transitions and center-paired uncertainty without using the scoring routines. The release includes the raw values for all selected changes and enough information to recount ties and rejections.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OMP_DYNAMIC=false
study=experiments/offset_v
mod=experiments.offset_v
work=$(mktemp -d)
assets=$(mktemp -d)
stats=python3
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/offset-v-256-20261216
curl -fsSL --retry 3 "$url/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$assets/SHA256SUMS" "$study/results/SHA256SUMS"
while read -r hash file; do
    curl -fsSL --retry 3 "$url/$file" -o "$assets/$file"
done < "$assets/SHA256SUMS"
(cd "$assets" && sha256sum -c SHA256SUMS)
"$stats" -B -m "$mod.verify" --archives "$assets"
for file in "$assets"/*.tar.zst; do tar --zstd -xf "$file" -C "$work"; done
"$stats" -B -m "$mod.recount" "$work"
python3 -S -B -m unittest experiments.offset_v.test_offset_v
```

The recount verifies the two fitted tables, all development counts and the chosen ID, each of the six confirmation and diagnostic panels, the independent audits, the sensitivity and residual tables and the joint adoption decision. It does not derive original coordinates from a digest. The public figure can be regenerated with Matplotlib using `python3 -m experiments.offset_v.illustrate figure.png`.

## Regenerate observations

This path requires little-endian Linux, GCC with C++20 and OpenMP, OpenSSL development files, and enough memory for a set of over 640 million binary64 centers. Use a large scratch directory. The reference parameter and callback runs used CPython 3.13.5. The vectorized analyses used NumPy 2.5.2 on CPython 3.14.4. Keep the environment and downloads from the recount above. Use `py` for the reference interpreter and `stats` for the NumPy interpreter.

First obtain the prior `confirm-*.params` and `first/confirm-*.groups` files from the [parent reconstruction](../turnback_v/REPRODUCE.md). Its release includes the group files. To regenerate only the old inputs and target keys, extract those archives into `$previous` and run the first block. The independent parameter reconstruction checks all previous manifests.

```sh
py=python3.13
previous=$(mktemp -d)
out=$(mktemp -d)
mkdir -p "$previous/depth" "$out/dev" "$out/first" "$out/repeat" "$out/results" "$out/transfer/first" "$out/transfer/repeat"
old=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/turnback-v-256-20261216
for p in confirm-a confirm-b; do
    curl -fsSL --retry 3 "$old/$p.tar.zst" -o "$previous/$p.tar.zst"
    grep "  $p.tar.zst$" experiments/turnback_v/results/SHA256SUMS | (cd "$previous" && sha256sum -c -)
    tar --zstd -xf "$previous/$p.tar.zst" -C "$previous"
done
"$py" -S -B -m experiments.turnback_v.prepare "$previous"
"$py" -S -B -m experiments.turnback_v.build "$previous/depth-measure" --depth-only
for p in confirm-a confirm-b; do
    "$previous/depth-measure" "$previous/$p.params" "$previous/first/$p.groups" "$previous/depth/$p.queries" 4
done
```

Recreate the same development prefixes and the entire old target set. The optional last argument to the native program checks every old 256-center trace digest before accepting the development rows. The packer reads the frozen calibration. Verify it first.

```sh
"$py" -S -B -m "$mod.build" "$out/measure"
for p in confirm-a confirm-b; do
    "$py" -S -B -m "$mod.targets" "$previous" "$out/dev" "$p"
    cmp "$out/dev/$p-targets.json" "$study/results/$p-targets.json"
    "$out/measure" "$p" "$previous/$p.params" "$out/dev/$p" 2097152 19 "$previous/first/$p.groups"
done
"$py" -S -B -m "$mod.calibrate" "$out/dev/confirm-a.rows" "$out/calibration.json"
cmp "$out/calibration.json" "$study/results/calibration.json"
for p in confirm-a confirm-b; do
    "$stats" -B -m "$mod.data" "$out/dev" "$p" --dev
    cmp "$out/dev/$p-packing.json" "$study/results/dev-$p-packing.json"
done
"$stats" -B -m "$mod.develop" "$out/dev" "$out/results"
cmp "$out/results/selection.json" "$study/results/selection.json"
```

Recreate both confirmation panels. For the original experiment the selection had to match the public copy before drawing fresh centers. The replay already has this file. Stress cases use the first 524,288 centers in the same streams.

```sh
"$py" -S -B -m "$mod.prepare" "$out"
cmp "$out/parameters.json" "$study/results/parameters.json"
for stage in first repeat; do
    workers=19
    if [ "$stage" = repeat ]; then workers=16; fi
    for p in stress-a stress-b confirm-a confirm-b; do
        size=18874368
        case "$p" in stress-*) size=524288;; esac
        "$out/measure" "$p" "$out/confirm-${p##*-}.params" "$out/$stage/$p" "$size" "$workers"
    done
done
for p in stress-a stress-b confirm-a confirm-b; do
    for ext in rows groups; do cmp "$out/first/$p.$ext" "$out/repeat/$p.$ext"; done
    "$stats" -B -m "$mod.data" "$out/first" "$p"
    cmp "$out/first/$p-packing.json" "$study/results/$p-packing.json"
    "$stats" -B -m "$mod.score" "$out/first" "$p" "$out/results"
done
"$stats" -B -m "$mod.score" "$out/first" adoption "$out/results"
cmp "$out/results/adoption.json" "$study/results/adoption.json"
```

The recalibration experiment uses 104-byte parameter records. It starts at the next unused center for these widths, with local index zero in the new stream.

```sh
"$stats" -B -m "$mod.recalibrate" "$out/first/stress-a.rows" "$out/transfer/calibration.bin" "$out/recalibration.json"
cmp "$out/recalibration.json" "$study/results/recalibration.json"
for k in a b; do
    p=stress-transfer-$k
    dd if="$out/confirm-$k.params" of="$out/transfer/$k.params" bs=851968 skip=64 count=256
    "$out/measure" "$p" "$out/transfer/$k.params" "$out/transfer/first/$p" 2097152 2
    "$out/measure" "$p" "$out/transfer/$k.params" "$out/transfer/repeat/$p" 2097152 3
    for ext in rows groups; do cmp "$out/transfer/first/$p.$ext" "$out/transfer/repeat/$p.$ext"; done
    "$stats" -B -m "$mod.transfer_score" "$out/transfer/first" "$p" "$out/results" --save
done
"$stats" -B -m "$mod.archives" "$assets" "$out/inventory.json" --raw "$out"
"$stats" -B -m "$mod.recount" "$out"
```

Verify the first and last groups, the full set of changed endpoints and the portable samples. The Linux portability reference uses the NumPy-enabled interpreter. Run the separate Mac commands on the same keys to compare both runtimes.

```sh
for p in stress-a stress-b confirm-a confirm-b stress-transfer-a stress-transfer-b; do
    folder="$out/first"
    param="$out/confirm-${p##*-}.params"
    case "$p" in stress-transfer-*) folder="$out/transfer/first"; param="$out/transfer/${p##*-}.params";; esac
    "$py" -S -B -m "$mod.reference" "$folder" "$param" "$p" "$out/results/$p-callbacks.json"
    "$py" -S -B -m "$mod.reference" "$folder" "$param" "$p" "$out/results/$p-changes.json" --changes
    "$stats" -B -m "$mod.audit" "$folder" "$p" "$out/results"
    for suffix in callbacks changes audit; do
        cmp "$out/results/$p-$suffix.json" "$study/results/$p-$suffix.json"
    done
    case "$p" in stress-a|stress-b) continue;; esac
    "$stats" -B -m "$mod.portability" "$p" "$out/$p.keys" "$out/$p.linux" --sample "$param" "$folder"
done
```

```sh
for p in confirm-a confirm-b stress-transfer-a stress-transfer-b; do
    python3 -S -B -m experiments.offset_v.portability "$p" "$out/$p.keys" "$out/$p.macos"
    python3 -S -B -m experiments.offset_v.portability "$p" "$out/$p.keys" "$out/$p-portability.json" --compare "$out/$p.linux" "$out/$p.macos"
done
```

## File formats

* Per group of 256 centers, `.groups` has 32 digest bytes and eight little-endian unsigned 16-bit counters per slot. The counters are four parent grades, the strict target count, eligible count, distinct native/V endpoints and inherited switches. The digest covers ordered center commitments including parameter bytes, paid traces, both endpoints, incumbent decisions, eligibility and all available features. See [measure.cpp](measure.cpp) and [reference.py](reference.py).
* Each little-endian `<IBBBB7d` row records center, slot, parent grade, alternative grade, improvement flag, position discrepancy, value discrepancy, local slope change, raw slope, scaled slope and the two final gaps. Grades count thresholds met among 0.01, 0.001 and 10⁻⁸. The additional experiment retains every eligible row. The main archives retain full rows for the selected endpoints in `.picked` and compress all eligible decisions into `.bins`. Ordered raw stream hashes are supplied so a native regeneration can also be compared.
* The five bytes in `.bins` are `<HBBB`. The first two bytes index the within-group case as center offset times slot count plus slot. The next byte packs parent and V grades in two bits each, improvement in one bit and the position bin in three bits. Each remaining nibble contains the first inclusive threshold met for error, local slope, raw match or scaled match. The group counters restore center indices. Ties are retained.
* `calibration.bin` uses `<Idd` for the center index and two slope measurements. The full historical `.targets` files retain eligible targets using the raw row format. Their denominators include excluded cases. The historical prefix and full depth replay overlap. Each contributes separate constraints to selection.
