# Reproduce the inner-band experiment

Run from the root of the repository at the release tag. The [protocol](PROTOCOL.md), [ranking implementation](https://github.com/RyoSpiralArchitect/spiral-opt/commit/a0403ab7589267d8787f6853994ae3f4b1afb98d) and [two locked winners](https://github.com/RyoSpiralArchitect/spiral-opt/commit/0afdae35488c87ba35c5d142081813572acaeda6) preceded the independent draws. Historical and fresh panels both use the names `confirm-a` and `confirm-b` in different directories.

The reference callback and parameter generator use CPython 3.13.5 on little-endian Linux x86-64. The analysis uses NumPy, SciPy and Matplotlib. The independent all-case tally uses the standard library. The native build requires GCC with OpenMP, GNU objcopy and OpenSSL 3 development files. The [execution receipt](results/run.json) records the exact versions and digests. The full draw reconstructs all 281,085,888 distinct center coordinates in memory. Use a high-memory machine and allow space for two parameter files of 5,452,595,200 bytes each, the group records and any repeats.

## Download the complete data and independently rescore the two grids

```sh
set -eu
py=python3.13
stats=python3
export OPENBLAS_NUM_THREADS=1
study=experiments/inner_band
out=$(mktemp -d)
fit=$(mktemp -d)
assets=$(mktemp -d)
base=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/inner-band-256-20261205
curl -fsSL --retry 3 "$base/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$assets/SHA256SUMS" "$study/results/SHA256SUMS"
while read -r digest file; do
    curl -fsSL --retry 3 "$base/$file" -o "$assets/$file"
done < "$assets/SHA256SUMS"
(cd "$assets" && sha256sum -c SHA256SUMS)
for p in confirm-a confirm-b; do
    zstd -qdc "$assets/development-$p.features.zst" > "$fit/$p.features"
    zstd -qdc "$assets/$p.features.zst" > "$out/$p.features"
    zstd -qdc "$assets/$p.combined.zst" > "$out/$p.combined"
    cp "$study/results/$p-overlay.json" "$study/results/$p-evidence.json" "$out/"
done
"$stats" -B -m experiments.inner_band.audit_training "$fit" "$fit/training-audit.json"
cmp "$fit/training-audit.json" "$study/results/training-audit.json"
"$stats" -B -m experiments.inner_band.profiles "$fit" "$fit/development-shapes.json" --figure "$fit/valley-shapes.png"
cmp "$fit/development-shapes.json" "$study/results/development-shapes.json"
```

The independent ranker uses prefix sums of sorted features and two-dimensional histograms. It checks every cell in both compressed ranking tables against scores computed from observed final gaps, including the expanded-window loss counts and all tie-breaks. The figure is drawn from recorded development profiles. Its pixels can vary with plotting-library and font versions.

## Recount the fresh panels and replay the public callbacks

```sh
"$py" -S -B -m experiments.inner_band.prepare "$out"
cmp "$out/parameters.json" "$study/results/parameters.json"
for p in confirm-a confirm-b; do
    "$stats" -B -m experiments.inner_band.analysis "$out" "$p"
    "$py" -S -B -m experiments.inner_band.audit "$out" "$p"
    "$py" -S -B -m experiments.inner_band.replay "$out" "$p" --workers 11
    for suffix in .json -audit.json -replay.json -examples.json; do
        cmp "$out/$p$suffix" "$study/results/$p$suffix"
    done
done
"$stats" -B -m experiments.inner_band.profiles "$out" "$out/fresh-shapes.json"
cmp "$out/fresh-shapes.json" "$study/results/fresh-shapes.json"
```

The vectorized tally and the separate standard-library tally decode all six observations per center and all ten roles. They check gross gains and losses at both levels, every earlier rescue, the gates, examples and center-clustered 99% intervals. The public replay executes each role separately on 24 complete groups in A and 26 in B. It executes each of the three band policies separately on every band record, including equal scores. To use the exterior branch directly, call `experiments.inner_band.run("exterior_window", fun, bounds, 256)`. The primary inner rule is `experiments.inner_band.run_locked(fun, bounds, 256)`. Both return the best paid observation and the hashes of the evaluation history and the decision.

## Regenerate the underlying measurements

Compile the parent evaluator and the independent band scanner in the same checkout.

```sh
"$py" -S -B -m experiments.short_flank.build "$out/measure"
g++ -std=c++20 -O3 -fopenmp -ffp-contract=off -fno-builtin-pow -Wall -Wextra \
    experiments/inner_band/scan.cpp -o "$out/scan"
for workers in 16 13; do
    pass=$(mktemp -d)
    cp "$out/parameters.json" "$pass/"
    for p in confirm-a confirm-b; do
        ln -s "$out/$p.params" "$pass/$p.params"
        "$out/measure" "$p" "$pass/$p.params" "$pass/$p.bin" 0 52428800 "$workers"
        "$out/scan" "$pass/$p.bin" "$pass/$p.params" "$pass/$p.band" "$workers"
        "$py" -S -B -m experiments.inner_band.evidence "$pass" "$pass" "$p" --workers 7
        "$py" -S -B -m experiments.inner_band.overlay "$pass" "$p"
        cmp "$pass/$p.combined" "$out/$p.combined"
        cmp "$pass/$p.features" "$out/$p.features"
        for item in evidence overlay; do
            cmp "$pass/$p-$item.json" "$study/results/$p-$item.json"
        done
    done
done
```

Each solver pays 256 calls. The common first 255 and either one or two distinct final evaluations are physically measured once per matched case by the full native evaluator. The independent scanner separately regenerates all cases where the parent still vetoed a distinct V, including threshold ties. It checks both final score categories before writing the membership bit. The evidence extractor replays both public endpoints for every band case and every unresolved threshold disagreement. These checks and the second full measurement each incur their own cost.

## Re-extract the historical shapes and regenerate the selection

The historical raw archives belong to the [short-flank release](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/short-flank-256-20261204). The first step generates the original two parameter streams and verifies their predecessor registries.

```sh
old=$(mktemp -d)
refit=$(mktemp -d)
previous=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/short-flank-256-20261204
"$py" -S -B -m experiments.short_flank.prepare "$old"
for p in confirm-a confirm-b; do
    curl -fsSL --retry 3 "$previous/$p.bin.zst" -o "$old/$p.bin.zst"
    zstd -qdc "$old/$p.bin.zst" > "$old/$p.bin"
    "$out/scan" "$old/$p.bin" "$old/$p.params" "$refit/$p.band" 12
    "$py" -S -B -m experiments.inner_band.evidence "$old" "$refit" "$p" --historical --workers 12
    cmp "$refit/$p.features" "$fit/$p.features"
done
"$stats" -B -m experiments.inner_band.training "$refit"
for file in extraction.json inner-scores.csv.gz exterior-scores.csv.gz selection.json; do
    cmp "$refit/$file" "$study/results/training/$file"
done
"$py" -S -B -m unittest -q experiments.inner_band.test_inner_band
```

Run the full repository suite with `python -B -m pytest -q --import-mode=importlib` to collect the experiment packages by qualified name. The initial tally required an explicit group count for its memory map. Concurrent rebuilds of a panel now stage each writer's combined file and manifest in a separate directory. A full-size simultaneous repack of B reproduced the released bytes. The two independent full passes verify the measurements separately.

## File layout

Each fresh panel consists of 819,200 groups of 64 centers. Each center contributes six cells in order, linear, quadratic and ripple, each at widths 0.015 and 0.06. A group in `.combined` is exactly 1,024 bytes.

| Bytes, inclusive | Contents |
| --- | --- |
| 0–847 | The complete [short-flank record](../short_flank/REPRODUCE.md), including 384 original case bytes, 48 plateau-protection bytes, 384 short-flank acceptance depths and the 32-byte group commitment to the original measurements. |
| 848–895 | All cases in the fixed 6.5–7 band, including ties. |
| 896–943 | Cases where the exterior rule changes the parent choice to V. |
| 944–991 | Cases where the inner rule changes the parent choice to V. |
| 992–1,023 | New group SHA-256. |

All three masks pack 384 bits, least significant bit first. For the new group hash concatenate ASCII `spiral-opt/inner-band/group/v1`, NUL, the 32-byte selection digest, the panel name, NUL, the little-endian unsigned 64-bit index of the group's first center, the previous 32-byte group commitment, the three masks and all sparse rows in the group's center/cell order.

Every `.features` file contains one 270-byte row for each in-band case. The little-endian Python struct is `<IBB32s19d10d`. Fields are the zero-based center index, the cell index, the previous case byte, the 32-byte prefix hash, five observed (x,y) pairs in spatial order, native x, V x, native y, V y, the two attained gaps, initial short span, fixed long span, extended short span, and the ten [inner features in order](geometry.py). Missing inner features use ten −1s. The two measured gaps use the best result over all 256 calls for the respective endpoint. The objective labels and reference minima are used for scoring after decisions. The policy reads only the paid observations and proposed coordinates.
