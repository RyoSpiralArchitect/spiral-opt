# Reproduce the long-side slope experiment

Use the repository at the release tag. The [first protocol](PROTOCOL.md) specifies the large signed grid and the cap comparator. The [additional protocol](FINE_PROTOCOL.md) records why the development data motivated a finer positive-slope octave. The [coarse lock](https://github.com/RyoSpiralArchitect/spiral-opt/commit/917d34b73eed33415a48ac8e2064b72e03307624) and [fine lock](https://github.com/RyoSpiralArchitect/spiral-opt/commit/7713bb516ffce62b7b00df04f0d2970785b72f8c) preceded both fresh draws. The [execution receipt](results/run.json) lists source and result digests, call counts and platforms.

Run the commands below from the repository root on little-endian Linux. The reference callback and parameter generator use CPython 3.13.5. The analysis interpreter needs NumPy, SciPy and Matplotlib. The native evaluator requires GCC/OpenMP, GNU objcopy and OpenSSL 3. The archive recount works from a few gigabytes of data. Regenerating the full draw needs enough memory for 412,157,888 distinct center coordinates. Each fresh parameter stream occupies 6,815,744,000 bytes.

## Retrieve the data, verify both rankings and recount the fresh outcomes

```sh
set -eu
py=python3.13
stats=python3
export OPENBLAS_NUM_THREADS=1
study=experiments/long_slope
out=$(mktemp -d)
fit=$(mktemp -d)
assets=$(mktemp -d)
base=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/long-slope-256-20261205
curl -fsSL --retry 3 "$base/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$study/results/SHA256SUMS" "$assets/SHA256SUMS"
while read -r hash file; do
    curl -fsSL --retry 3 "$base/$file" -o "$assets/$file"
done < "$assets/SHA256SUMS"
(cd "$assets" && sha256sum -c SHA256SUMS)
for p in confirm-a confirm-b; do
    for ext in slopes witness; do
        zstd -qdc "$assets/development-$p.$ext.zst" > "$fit/$p.$ext"
    done
    for ext in ledger slopes witness; do
        zstd -qdc "$assets/$p.$ext.zst" > "$out/$p.$ext"
    done
    cp "$study/results/$p-ledger.json" "$out/"
    "$stats" -B -m experiments.long_slope.analysis "$out" "$p"
    "$stats" -B -m experiments.long_slope.audit "$out" "$p"
    cmp "$out/$p.json" "$study/results/$p.json"
    cmp "$out/$p-audit.json" "$study/results/$p-audit.json"
done
"$stats" -B -m experiments.long_slope.audit_training "$fit" "$out/ranking-audit.json"
cmp "$out/ranking-audit.json" "$study/results/ranking-audit.json"
"$stats" -B -m experiments.long_slope.profiles "$fit" "$out/development-shapes.json"
"$stats" -B -m experiments.long_slope.profiles "$out" "$out/fresh-shapes.json"
"$stats" -B -m experiments.long_slope.diagnostics "$fit" "$out/development-details.json"
"$stats" -B -m experiments.long_slope.diagnostics "$out" "$out/fresh-details.json" \
    --development "$fit" --figure "$out/long-slope.png"
for item in development-shapes fresh-shapes development-details fresh-details; do
    cmp "$out/$item.json" "$study/results/$item.json"
done
```

The independent ranker binary-searches the sorted slopes of cases actually gained or lost. It verifies all 188,506 entries in the first ranking and the counts for every fine bin. For each of the 4,096 lower edges it verifies how many upper edges qualify, the best of those upper edges, all gains at that edge, and the final winner. These sufficient statistics determine every fine-window score, including disqualified candidates. The [paired analysis](analysis.py) uses the joint distribution of the two widths. The [independent audit](audit.py) decodes marginal outcomes, reconstructs the five choice masks, verifies all group commitments and recomputes paired variances directly from the affected center indices.

## Regenerate the fresh measurements and public callback traces

Each of the twelve logical roles receives exactly 256 evaluations per matched case. The first 255 coordinates are shared and the full native evaluator pays each distinct final coordinate once. The separate geometry census remeasures the two possible endpoints and verifies their success categories on every still-vetoed candidate, including threshold ties.

```sh
"$py" -S -B -m experiments.long_slope.prepare "$out"
cmp "$out/parameters.json" "$study/results/parameters.json"
"$py" -S -B -m experiments.short_flank.build "$out/measure"
g++ -std=c++20 -O3 -fopenmp -ffp-contract=off -fno-builtin-pow -Wall -Wextra \
    "$study/census.cpp" -o "$out/census"
for workers in 20 17; do
    pass=$(mktemp -d)
    census_workers=8
    if [ "$workers" = 17 ]; then census_workers=6; fi
    for p in confirm-a confirm-b; do
        ln -s "$out/$p.params" "$pass/$p.params"
        "$out/measure" "$p" "$pass/$p.params" "$pass/$p.bin" 0 65536000 "$workers"
        "$out/census" "$pass/$p.bin" "$pass/$p.params" "$pass/$p" "$census_workers"
        "$stats" -B -m experiments.long_slope.ledger "$pass" "$p"
        cmp "$pass/$p.ledger" "$out/$p.ledger"
        cmp "$pass/$p.slopes" "$out/$p.slopes"
        cmp "$pass/$p-ledger.json" "$study/results/$p-ledger.json"
    done
done
for p in confirm-a confirm-b; do
    "$py" -S -B -m experiments.long_slope.replay "$pass" "$p" --workers 8
    "$py" -S -B -m experiments.long_slope.groups "$pass" "$p" --workers 6
    cmp "$pass/$p.witness" "$out/$p.witness"
    for item in replay groups examples; do
        cmp "$pass/$p-$item.json" "$study/results/$p-$item.json"
    done
done
```

The sparse public replay runs seven callbacks separately on every unresolved threshold disagreement, every earlier exterior acceptance and a deterministic sample of nonflat ties. Complete-group replay separately runs all twelve callbacks on the first, middle and last group and those containing the published first examples. It verifies the inherited commitment against actual histories. Full native passes used 20 and 17 workers. The two fresh geometry censuses used 8 and 6.

## Refit from the preceding study

The [preceding release](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/inner-band-256-20261205) supplies the raw group commitments. The earlier registry generator reproduces its parameters. In the following snippet one can reconstruct the first 848 bytes of every earlier group as the native input without rerunning its 256 evaluations.

```sh
old=$(mktemp -d)
tables=$(mktemp -d)
prior=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/inner-band-256-20261205
"$py" -S -B -m experiments.inner_band.prepare "$old"
for p in confirm-a confirm-b; do
    curl -fsSL --retry 3 "$prior/$p.combined.zst" -o "$old/$p.combined.zst"
    zstd -qdc "$old/$p.combined.zst" > "$old/$p.combined"
    "$stats" - "$old/$p.combined" "$old/$p.bin" <<'PY'
import sys
import numpy as np
with open(sys.argv[1],"rb") as src, open(sys.argv[2],"wb") as target:
    while data := src.read(4096*1024):
        target.write(np.frombuffer(data,dtype="u1").reshape(-1,1024)[:,:848].tobytes())
PY
    "$out/census" "$old/$p.bin" "$old/$p.params" "$old/$p" 14
    cmp "$old/$p.slopes" "$fit/$p.slopes"
    "$py" -S -B -m experiments.long_slope.replay "$old" "$p" --workers 8
    cmp "$old/$p.witness" "$fit/$p.witness"
done
"$stats" -B -m experiments.long_slope.training "$old" "$tables"
"$stats" -B -m experiments.long_slope.fine_training "$old" "$tables"
for file in scores.csv.gz selection.json fine-bins.csv fine-frontier.csv fine-selection.json; do
    cmp "$tables/$file" "$study/results/training/$file"
done
"$py" -S -B -m unittest -q experiments.long_slope.test_long_slope
```

The repository suite uses `python -B -m pytest -q --import-mode=importlib`. The experimental API exposes `experiments.long_slope.run(mode, fun, bounds, 256)`. Use `"fine"` for the extra small-slope comparison, `"window"` for the original signed window, `"cap"` for its cap comparator and `"all"` for the unrestricted nonflat control. The original registered experiment entry point `run_locked` runs the original window. Each optimizer returns the best paid observation and separate hashes for its evaluations and final decision.

## Archive formats

A confirmation ledger has 1,024,000 groups of 64 centers. At each center the six cells are linear, quadratic, ripple, each at widths 0.015 then 0.06. The group occupies 1,120 bytes.

| Bytes, inclusive | Contents |
| --- | --- |
| 0–847 | Complete [short-flank parent group](../short_flank/REPRODUCE.md), including the original commitments to paid measurements. |
| 848–895 | Previous exterior additions. |
| 896–943 | All eligible long nonflat intervals. |
| 944–991 | Additional choices by the original signed window. |
| 992–1,039 | Additional choices by the original cap comparator. |
| 1,040–1,087 | Additional choices by the fine window. |
| 1,088–1,119 | New group SHA-256. |

All five masks use least significant bit first. For the new group hash concatenate ASCII `spiral-opt/long-slope/group/v1`, NUL, the 32-byte fine-selection digest, the panel name, NUL, a little-endian uint64 first center index, the previous 32-byte group digest, the five masks and the group's sparse slope rows in order. The earlier exterior parent and new policies retain all earlier protected decisions outside their additional masks.

Every eligible case, including ties, contributes one little-endian 32-byte `.slopes` row with format `<IBBbB3d`. Fields are the zero-based center index, cell, inherited case byte, spatial direction of the long interval (−1 left, +1 right), reserved zero, signed normalized slope, and the long and short initial spans in their own fitted half-widths.

The `.witness` rows use `<IBB32s18d` (182 bytes). They contain the center, cell, case byte, ordered 255-evaluation prefix SHA-256, three (x,y) pairs at the best and its immediate neighbors in spatial order, the long near/far (x,y) pairs in outward order, the native and V final (x,y) pairs, the attained native and V gaps, the signed slope from the actual policy and the ratio recomputed from the original coordinates and heights. The latter calculation changes the order of floating-point operations. Both numerical descriptions refer to the same observations.
