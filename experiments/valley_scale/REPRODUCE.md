# Reproduce the valley-scale measurements

The experiment uses an endpoint-preserving 208-point scout and exactly 256 paid objective evaluations per policy. Start at the repository root. The Python solver and frozen policies use the standard library. The scorers use NumPy and SciPy. The figure uses Matplotlib. The native runner was built on little-endian Linux with GCC, OpenMP, zstd and OpenSSL 3. The [receipt](results/run.json) records the actual versions and source digests.

## Recount the public observations

```sh
set -eu
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
assets=$(mktemp -d)
stats=python3
py=python3.13
study=experiments/valley_scale
download=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/valley-scale-256-20261207
curl -fsSL --retry 3 "$download/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$assets/SHA256SUMS" "$study/results/SHA256SUMS"
while read -r digest file; do
    curl -fsSL --retry 3 "$download/$file" -o "$assets/$file"
done < "$assets/SHA256SUMS"
(cd "$assets" && sha256sum -c SHA256SUMS)
"$py" -S -B -m experiments.valley_scale.verify --archives "$assets"
for file in "$assets"/*.tar.zst; do
    tar --zstd -xf "$file" -C "$work"
done

for module in develop anchor_select shoulder_select; do
    "$stats" -B -m "experiments.valley_scale.$module" "$work"
done
for file in selection development anchor-selection anchor-development shoulder-selection shoulder-development; do
    cmp "$work/$file.json" "$study/results/$file.json"
done
for p in confirm-a confirm-b challenge-a challenge-b; do
    "$stats" -B -m experiments.valley_scale.score "$work" "$p" --extended
    "$stats" -B -m experiments.valley_scale.audit "$work" "$p"
    cmp "$work/$p-extended.json" "$study/results/$p-extended.json"
    cmp "$work/$p-audit.json" "$study/results/$p-audit.json"
done
for s in a b; do
    "$stats" -B -m experiments.valley_scale.paired "$work" "$s"
    cmp "$work/paired-$s.json" "$study/results/paired-$s.json"
done
"$py" -S -B -m experiments.valley_scale.adoption "$work"
cmp "$work/adoption.json" "$study/results/adoption.json"
"$stats" -B -m experiments.valley_scale.plot "$work" "$work/recovery.png"
```

The development archives contain the derived case features in exactly the order of the preceding release's sparse records. Each new panel archive contains every endpoint score and the features of every eligible last-step decision. The two challenge panels reuse the first 2,097,152 respective A/B centers. Their six slots match the last six slots of the corresponding full panel. The paired recount compares identical center, width, family, grid and competitor depth.

## Regenerate objective calls

The previous 477,693,888 distinct centers must be regenerated to reproduce the fresh parameter streams. This historical check uses substantial RAM. For an independent recount from the public data alone, use the first section.

```sh
"$py" -S -B -m experiments.valley_scale.prepare "$work"
cmp "$work/parameters.json" "$study/results/parameters.json"
"$py" -S -B -m experiments.valley_scale.build "$work/measure"
"$py" -S -B -m experiments.valley_scale.build "$work/companion" --anchors
for s in a b; do
    for generation in first repeat; do
        out=$(mktemp -d)
        if [ "$generation" = first ]; then jobs=19; small=4; else jobs=16; small=3; fi
        "$work/measure" fresh "confirm-$s" "$work/confirm-$s.params" "$out/confirm-$s" 8388608 "$jobs"
        "$work/companion" challenge "challenge-$s" "$work/confirm-$s.params" "$out/challenge-$s" 2097152 "$small"
        for kind in confirm challenge; do
            if [ "$kind" = confirm ]; then mode=standard; else mode=altered; fi
            p=$kind-$s
            "$work/companion" "$mode" "$work/confirm-$s.params" "$out/$p.features" "$out/$p.anchors" "$small"
            for ext in ledger features anchors wings; do cmp "$out/$p.$ext" "$work/$p.$ext"; done
        done
    done
    for kind in confirm challenge; do
        p=$kind-$s
        if [ "$kind" = confirm ]; then mid=65536; end=131071; else mid=16384; end=32767; fi
        "$py" -S -B -m experiments.valley_scale.reference "$work" "$p" "$work/confirm-$s.params" 0 "$mid" "$end" --workers 3 --extended
        "$stats" -B -m experiments.valley_scale.reference "$work" "$p" "$work/confirm-$s.params" --workers 3 --examples --extended
        for suffix in reference examples; do
            cmp "$work/$p-extended-$suffix.json" "$study/results/$p-extended-$suffix.json"
        done
    done
done
"$py" -S -B -m unittest -q experiments.valley_scale.test_valley_scale
"$stats" -B -m pytest -q --import-mode=importlib
```

To remeasure the historical development rows, obtain the two uncompressed `.slopes` files and generate the matching `.params` streams using the [previous experiment's instructions](../phase_slope/REPRODUCE.md). Set `previous` to that directory.

```sh
out=$(mktemp -d)
for p in confirm-a confirm-b; do
    "$work/measure" dev "$previous/$p.params" "$previous/$p.slopes" "$out/dev-$p.features" 18
    "$work/companion" dev "$previous/$p.params" "$out/dev-$p.features" "$out/dev-$p.anchors" 16
    for ext in features anchors wings; do cmp "$out/dev-$p.$ext" "$work/dev-$p.$ext"; done
done
```

## Binary formats

All integers and floats in the sparse records are little-endian. Every 64 centers in a `.ledger` contain 64 consecutive rows of two bytes per case, followed by the SHA-256 of the 64 center commitments. There are 54 cases per center in a full panel and six in a challenge panel, ordered by `design.panel_cells(panel)`. In the first byte, bits 0–1 and 2–3 give the native and V hit category (0 misses 0.01, 1 hits 0.01, 2 hits 0.001). Bits 4–7 identify distinct offers and the curvature, veto and bilateral flags. In the second, bits 0–3 are the exterior choice, terminal eligibility, and the previous fine and raw additions.

A center commitment begins with ASCII `spiral-opt/valley-scale/center/v1`, NUL, and the 104-byte parameter row. For each case append a one-byte slot, the two decision bytes, 257 ordered big-endian binary64 (x,y) pairs and the optional 104-byte feature row. Pair 257 repeats the native pair when the offers coincide. The group commitment begins with `spiral-opt/valley-scale/group/v1`, NUL, the panel name, NUL, the little-endian uint64 index of its first center and the 64 digests.

Each `.features` row has format `<IBBBB12d` with center, slot, score, flags, zero padding and twelve doubles. The values are the steeper inner secant, slope balance, bracket span divided by the inferred half-width, clipped V residual, competing-floor ratio, closest midpoint error, inferred V-floor height, old raw slope ratio and the two long-side (x,y) observations in outward order. The aligned `.anchors` and `.wings` streams contain five and twelve little-endian doubles per row. Anchor errors follow the estimator order in `anchors.NAMES`. Six shoulder errors per monotonic direction follow the fourth-point tolerances in `shoulder.TOLS`. A missing fit is coded as 2. The companion executable reconstructs and verifies every feature row byte-for-byte against paid callbacks before writing either stream.

## Opt-in solver

```python
from experiments.valley_scale import minimize

result = minimize(lambda x: abs(x - 0.7), (-16, 16), budget=256, phase=0.125)
print(result["x"], result["fun"], result["physical"], result["trace_sha256"])
```

Use `run("exterior", ...)`, `run("selected", ...)`, `run("anchor", ...)`, `run("shoulder", ...)` or `run("integrated", ...)` to select a particular measured branch. The policy receives a callback, bounds, and the search phase. Its last-point gate reads the information available after 255 observations. The experimental entry point reads the [recorded adoption decision](results/adoption.json).
