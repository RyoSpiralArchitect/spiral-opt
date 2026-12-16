# Reproduce the last-query turnback

Run from the root of spiral-opt. The optimizer is experimental and accepts the four registered scout phases in grid spacings. Its only decision inputs are the paid observations, bounds, phase and the inherited offers. The known minimum and the alternate terminal grade are available to the scoring harness only.

```python
import math
from experiments.turnback_v import run, minimize

def objective(x):
    return min(1.0 - math.exp(-x*x), abs((x + 13.07760414435469) / .0125) - 1.0,
               ((x - 4.188655056260085) / 1.1342087958785547)**2 - .4)

for policy in ("parent", "negative", "response", "selected"):
    result = run(policy, objective, (-16, 16), phase=3/8, capture=True)
    assert len(result["observations"]) == result["physical"] == result["logical"] == 256
    print(policy, result["decision"]["changed"], result["fun"], result["trace_sha256"])
adopted = minimize(objective, (-16, 16), phase=3/8)
```

Rule 0 is the earlier flank rule 119. Rule 1 takes any actionable negative response. Rule 30 takes only the registered one-sided interval. Rule 1478 adds a depth contrast. The names `selected` and `diagnostic` read the development lock. Only `minimize` reads the [joint decision](results/adoption.json). The example is historical A, center 33113, slot 18. The public package defaults outside this study are unchanged.

## Recount without rerunning the objectives

The release contains the two disjoint confirmation panels and the historical development subsets used for selection. The following uses GNU tar with zstd, Coreutils, Python with NumPy and either Python 3.14's zstd reader or the `zstandard` module. Run with assertions enabled.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
assets=$(mktemp -d)
study=experiments/turnback_v
mod=experiments.turnback_v
stats=python3
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/turnback-v-256-20261216
curl -fsSL --retry 3 "$url/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$assets/SHA256SUMS" "$study/results/SHA256SUMS"
while read -r digest file; do
    curl -fsSL --retry 3 "$url/$file" -o "$assets/$file"
done < "$assets/SHA256SUMS"
(cd "$assets" && sha256sum -c SHA256SUMS)
"$stats" -B -m "$mod.verify" --archives "$assets"
tar --zstd -xf "$assets/development.tar.zst" -C "$work"
cp "$study"/results/confirm-*-development.json "$study"/results/confirm-*-contrast.json "$work/dev/"
"$stats" -B -m "$mod.develop" "$work/dev" "$work"
"$stats" -B -m "$mod.guard_select" "$work/dev" "$work"
"$stats" -B -m "$mod.neighborhood" "$work/neighborhood.json"
for f in development selection guard-development guard-selection neighborhood; do
    cmp "$work/$f.json" "$study/results/$f.json"
done
for p in confirm-a confirm-b; do
    tar --zstd -xf "$assets/$p.tar.zst" -C "$work"
    "$stats" -B -m "$mod.score" "$work/first" "$p" "$work/$p.json"
    "$stats" -B -m "$mod.audit" "$assets/$p.tar.zst" "$work/$p.json" "$work/$p-audit.json"
    cmp "$work/$p.json" "$study/results/$p.json"
    cmp "$work/$p-audit.json" "$study/results/$p-audit.json"
done
"$stats" -B -m "$mod.gaps" "$work/first" "$work/gaps.json"
cmp "$work/gaps.json" "$study/results/gaps.json"
"$stats" -B -m "$mod.adoption" "$work" "$work/adoption.json"
cmp "$work/adoption.json" "$study/results/adoption.json"
```

The independent NumPy audit reads the archive directly, rebuilds masks from numeric bounds, checks gap grades, counts every gain and loss, and recomputes the center-paired intervals including zero-change centers. Group counters are the source for untouched cases. Their hashes cannot recover the original coordinates. Recreate those traces from the seeds below.

## Regenerate and measure

Use little-endian Linux, CPython 3.13 (the canonical run used 3.13.5), GCC with C++20 and OpenMP, OpenSSL 3 development files and enough RAM for the historical registry. The original process used roughly 36 GB of resident memory during the registry rebuild. Keep the environment and files from the recount above.

```sh
py=python3.13
out="$work/rebuilt"
mkdir -p "$out/old" "$out/dev" "$out/first" "$out/repeat"
old=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/measured-v-256-20261208
for p in confirm-a confirm-b; do
    curl -fsSL --retry 3 "$old/$p.tar.zst" -o "$out/old/$p.tar.zst"
    "$py" -S -B -m "$mod.history" regenerate "$out/old" "$p"
    "$stats" -B -m "$mod.history" extract "$out/old" "$p"
    cmp "$out/old/$p.queries" "$work/old/$p.queries"
    "$py" -S -B -m "$mod.replay" "$out/old" "$out/dev" "$p" --workers 4
    cmp "$out/dev/$p.rows" "$work/dev/$p.rows"
    cmp "$out/dev/$p-development.json" "$study/results/$p-development.json"
done
"$py" -S -B -m "$mod.develop" "$out/dev" "$out"
"$py" -S -B -m "$mod.guard_select" "$out/dev" "$out" --previous "$out/old"
for p in confirm-a confirm-b; do
    cmp "$out/dev/$p-contrast.json" "$study/results/$p-contrast.json"
done
for f in development selection guard-development guard-selection; do
    cmp "$out/$f.json" "$study/results/$f.json"
done
"$py" -S -B -m "$mod.prepare" "$out"
cmp "$out/parameters.json" "$study/results/parameters.json"
"$py" -S -B -m "$mod.build" "$out/measure"
export OMP_DYNAMIC=false
for stage in first repeat; do
    workers=19
    if [ "$stage" = repeat ]; then workers=16; fi
    for p in confirm-a confirm-b; do
        "$out/measure" "$p" "$out/$p.params" "$out/$stage/$p" 16777216 "$workers"
        for ext in rows groups; do cmp "$out/$stage/$p.$ext" "$work/first/$p.$ext"; done
    done
done
for p in confirm-a confirm-b; do
    "$py" -S -B -m "$mod.reference" "$out/first" "$out/$p.params" "$p" "$out/$p-callbacks.json" --groups 0 65535
    "$py" -S -B -m "$mod.reference" "$out/first" "$out/$p.params" "$p" "$out/$p-changes.json"
    "$py" -S -B -m "$mod.location" "$out/first" "$out/$p.params" "$work/$p.json" "$out/$p-location.json"
    "$py" -S -B -m "$mod.footprint" "$out/$p.params" "$out/first" "$work/$p.json" "$out/$p-footprint.json"
    for f in callbacks changes location footprint; do cmp "$out/$p-$f.json" "$study/results/$p-$f.json"; done
    "$py" -S -B -m "$mod.portability" "$out/first" "$p" "$work/$p.linux" --params "$out/$p.params"
done
```

The [post-confirmation depth diagnostic](DEPTH.md) rebuilds slots 30 and 31 for the same centers. It checks all group counts, extracts every strict curvature-V target in these slots and verifies them against the public callback. It is separate from adoption.

```sh
"$py" -S -B -m "$mod.build" "$out/depth-measure" --depth-only
for p in confirm-a confirm-b; do
    "$out/depth-measure" "$out/$p.params" "$out/first/$p.groups" "$out/$p.depth-queries" 4
    "$py" -S -B -m "$mod.depth" "$out/first" "$out/$p.params" "$out/$p.depth-queries" "$work/$p.json" "$out/$p-depth.json"
    cmp "$out/$p-depth.json" "$study/results/$p-depth.json"
    "$py" -S -B -m "$mod.depth" "$out/first" "$out/$p.params" "$out/$p.depth-queries" "$work/$p.json" "$out/$p-verified.json" --offsets "$out/$p-offsets.json"
    cmp "$out/$p-verified.json" "$study/results/$p-depth.json"
    cmp "$out/$p-offsets.json" "$study/results/$p-offsets.json"
done
```

For a cross-runtime check, copy the Linux portability tables and the extracted `first` directory to a second system. Run the following in a checkout with `work` and `mod` set as above. The second system regenerates the entire parameter byte stream using recorded duplicate indices and checks its SHA-256. It stores only the requested centers. Precise transcendental results can depend on the platform.

```sh
for p in confirm-a confirm-b; do
    python3 -S -B -m "$mod.portability" "$work/first" "$p" "$work/$p.macos"
    python3 -S -B -m "$mod.portability" "$work/first" "$p" "$work/$p-portability.json" \
        --compare "$work/$p.linux" "$work/$p.macos"
done
```

The [additional location check](FOOTPRINT.md) uses the known benchmark centers offline. To regenerate the figure after the recount, use Matplotlib and one of the Japanese fonts listed in `plot.py`. Font and rendering versions may change PNG bytes.

```sh
"$stats" -B -m "$mod.plot" "$work/first" "$study/results" "$work/turnback.png"
```

## Ledger conventions

* A historical query is `<IBBBB` in Python struct notation. It contains the zero-based center index, slot, parent grade, alternative grade and padding. Historical development rows are `<IBBBB5d`. The padding becomes the nested shape mask, followed by response, predicted value, predicted drop, parent gap and V gap. Only actionable changes of grade are needed to reconstruct the historical ranking. The additional contrast records are in Git.
* Every actionable fresh case is saved, including ties. Each `<IBBBB6d` row appends the measured depth contrast or −1 for unavailable. The group stream is `<32s378H` per 256 centers. The 54 slots each have four parent grade counts, the strict target count, the count of distinct actionable negative returns and the number of distinct native/V endpoints. Grades 0 through 3 indicate how many thresholds among 0.01, 0.001 and 10⁻⁸ the best paid value attains.
* Each group digest binds the panel, starting center and ordered center digests. Each center digest binds the 13 binary64 parameters and all 54 traces. Each trace contains the incumbent decision fields, the common 255 observations, the two terminal observations (coincident endpoints stored twice but charged once), the curvature and action flags, and the complete row when eligible. [The callback check](reference.py) reconstructs these bytes. [The public solver](./__init__.py) also returns individual decision and evaluation hashes.
* The optimizer has 256 calls. The comparison harness spends one extra call where distinct terminal alternatives are needed. The repeat, historical replays, public callbacks, geometry checks and portability samples are separate measurements. They are never additional policy budget or additional independent samples.
