# Reproduce the two-slope experiment

## Run the optimizer

From the repository root, with assertions enabled, try two historical cases using only the Python standard library. The returned minimum always comes from one of the 256 paid observations. The solver receives the callable, bounds, budget and grid phase. Only the scorer uses the known depth.

```python
from experiments.outer_v import minimize, run
from experiments.outer_v.test_outer_v import FLAT, BOWL, objective

for case in (FLAT, BOWL):
    fn, phase, depth = objective(case)
    for key in ("parent", "flip", "geometry", "selected"):
        r = run(key, fn, (-16., 16.), phase=phase, capture=True)
        assert r["physical"] == r["logical"] == len(r["observations"]) == 256
        print(key, r["decision"]["changed"], r["fun"] + depth, r["trace_sha256"])
    print(minimize(fn, (-16., 16.), phase=phase)["fun"] + depth)
```

`parent` retains offset rule 2007. `selected` is the development winner. Only `minimize` reads [adoption.json](results/adoption.json). All existing entry points are unchanged. The new solver is opt-in. The [plot](results/slopes.png) can be regenerated with Matplotlib using `python3 -m experiments.outer_v.illustrate slopes.png`.

## Recount the released data

Use GNU tar, zstd, Coreutils, Python with NumPy and either Python 3.14's zstd reader or the `zstandard` module. This route needs only the new release and this checkout. It reconstructs the sweep, selection, common comparisons, gain intervals, signed outer-slope diagnostic and joint adoption test. The [independent audit](audit.py) uses reverse cumulative histograms to recount the entire grid and a separate reader for the confirmation bytes.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OMP_DYNAMIC=false
study=experiments/outer_v
mod=experiments.outer_v
work=$(mktemp -d)
assets=$(mktemp -d)
stats=python3
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/outer-v-256-20261217
curl -fsSL --retry 3 "$url/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$assets/SHA256SUMS" "$study/results/SHA256SUMS"
while read -r hash file; do
    curl -fsSL --retry 3 "$url/$file" -o "$assets/$file"
done < "$assets/SHA256SUMS"
(cd "$assets" && sha256sum -c SHA256SUMS)
"$stats" -B -m "$mod.verify" --archives "$assets"
for file in "$assets"/*.tar.zst; do tar --zstd -xf "$file" -C "$work"; done
"$stats" -B -m "$mod.recount" "$work"
python3 -S -B -m unittest experiments.outer_v.test_outer_v
```

The development archive contains one `.obs` file per panel. The four fresh archives include the [parent group and bin streams](../offset_v/REPRODUCE.md) plus all eligible observations, including ties. Each 120-byte little-endian [record](ledger.py) starts with the zero-based center index (uint32), slot, parent grade, alternative grade and turn (four bytes). A grade is the number of thresholds met. Turn codes 0, 1 and 2 mean tie, flip and same side. Fourteen binary64 values follow in [feature order](__init__.py), ending with the two attained gaps. In particular `raw` and `scaled` are relative errors to the nearest earlier level. A mask hash covers one byte per opportunity in order.

Pool counters in each slot are the four grade counts after 2007, the remaining strict targets under the inherited curvature test, all unclaimed rule 84 opportunities (including ties), comparison endpoints, and inherited switches from 1478. The two middle counts have different membership criteria. Each subgroup's `targets` counts only strict misses that would be recovered inside the rule 84 opportunities. The stress centers are a subset of the main centers. Do not add them to the independent sample size.

## Regenerate the observations

Use little-endian Linux, GCC with C++20 and OpenMP, OpenSSL development files, and ample memory for a set of over 683 million binary64 centers. The reference build used CPython 3.13.5 for parameters and callbacks and CPython 3.14.4 with NumPy 2.5.2 for statistics. Keep the environment from the previous block. Use a large scratch directory. The old public release is needed only for the historical streams. To recompute those streams from the original seeds see the [previous protocol](../offset_v/REPRODUCE.md).

```sh
py=python3.13
previous=$(mktemp -d)
out=$(mktemp -d)
mkdir -p "$out/dev" "$out/first" "$out/repeat" "$out/results"
old=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/offset-v-256-20261216
"$py" -S -B -m experiments.offset_v.prepare "$previous"
cmp "$previous/parameters.json" experiments/offset_v/results/parameters.json
for p in stress-a stress-b confirm-a confirm-b; do
    curl -fsSL --retry 3 "$old/$p.tar.zst" -o "$previous/$p.tar.zst"
    grep "  $p.tar.zst$" experiments/offset_v/results/SHA256SUMS | (cd "$previous" && sha256sum -c -)
    tar --zstd -xf "$previous/$p.tar.zst" -C "$previous"
    "$stats" -B -m "$mod.pool" "$previous/first" "$p" "$out/dev" --history
    "$py" -S -B -m "$mod.replay" "$out/dev" "$previous/confirm-${p##*-}.params" "$p"
    for r in pool replay; do
        cmp "$out/dev/$p-$r.json" "$study/results/dev-$p-$r.json"
        cp "$out/dev/$p-$r.json" "$out/results/dev-$p-$r.json"
    done
    cmp "$out/dev/$p.obs" "$work/dev/$p.obs"
done
"$stats" -B -m "$mod.develop" "$out/dev" "$out/results" "$out/results"
cmp "$out/results/selection.json" "$study/results/selection.json"
cmp "$out/results/development.csv" "$study/results/development.csv"
```

The original run waited for public verification of the selection before drawing either fresh panel. This rerun already has the selection. The kernel is the unmodified offset measurement program. It records both final options and charges each distinct comparison endpoint once. No alternative outcome enters the optimizer.

```sh
"$stats" -B -m experiments.offset_v.build "$out/measure"
"$py" -S -B -m "$mod.prepare" "$out"
cmp "$out/parameters.json" "$study/results/parameters.json"
for stage in first repeat; do
    workers=19
    if [ "$stage" = repeat ]; then workers=16; fi
    for p in stress-a stress-b confirm-a confirm-b; do
        size=20971520
        case "$p" in stress-*) size=1048576;; esac
        "$out/measure" "$p" "$out/confirm-${p##*-}.params" "$out/$stage/$p" "$size" "$workers"
    done
done
for p in stress-a stress-b confirm-a confirm-b; do
    params="$out/confirm-${p##*-}.params"
    for ext in rows groups; do cmp "$out/first/$p.$ext" "$out/repeat/$p.$ext"; done
    "$stats" -B -m "$mod.pool" "$out/first" "$p" "$out/first" --pack
    "$py" -S -B -m "$mod.replay" "$out/first" "$params" "$p" --selection "$out/results/selection.json"
    "$py" -S -B -m experiments.offset_v.reference "$out/first" "$params" "$p" "$out/results/$p-samples.json"
    cmp "$out/results/$p-samples.json" "$study/results/$p-samples.json"
    case "$p" in confirm-*)
        "$stats" -B -m "$mod.remainder" "$out/first" "$params" "$p" "$out/results/$p-remainder.json"
        cmp "$out/results/$p-remainder.json" "$study/results/$p-remainder.json"
    ;; esac
    for r in pool replay; do cmp "$out/first/$p-$r.json" "$study/results/$p-$r.json"; done
    for ext in bins groups obs; do cmp "$out/first/$p.$ext" "$work/first/$p.$ext"; done
done
"$stats" -B -m "$mod.recount" "$out"
```

For each opportunity the callback replay compares the 255-point prefix, both endpoints, the scores and the chosen trace. A second run with two workers checked that isolating the mutable return data from the cached levels and rule did not change any observation or decision hash. The compressed assets preserve group commitments and decision data. To inspect the coordinates regenerate the parameters and run the [callbacks](replay.py).

The [remainder diagnostic](REMAINDER.md) uses the statistics interpreter for both locating groups and replaying them. The public recount verifies their per-slot counts. Recovering the identities and exact positions of those remaining cases requires the parameter files. The extra endpoint queries in this diagnostic are separately counted in [the receipt](results/run.json).

## Compare platforms

For each panel use the corresponding parameters and the unpacked observations. The scan invokes the same selected solver once per key. Each first group is a separate sample and can overlap the opportunity set. The flat column compares rule 8821's decision on the paid features, without an extra evaluation. A different math library can change coordinates and hashes.

```sh
p=confirm-a
params="$out/confirm-${p##*-}.params"
"$py" -S -B -m "$mod.portability" "$p" "$p.keys" "$p.linux" --sample "$params" "$work/first"
# Copy the keys to the second runtime and copy its output back.
python3 -S -B -m "$mod.portability" "$p" "$p.keys" "$p.macos"
"$py" -S -B -m "$mod.portability" "$p" "$p.keys" "$p.json" --compare "$p.linux" "$p.macos" "$work/first"
```
