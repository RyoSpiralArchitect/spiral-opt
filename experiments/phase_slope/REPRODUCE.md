# Reproduce the scout-phase experiment

The [protocol](PROTOCOL.md) fixes the inclusive raw-ratio bounds, four phases, two fresh panel seeds, sample size and adoption conditions. The [previous report](../long_slope/REPORT.ja.md) supplies the observation that motivated the bounds. The [execution receipt](results/run.json) contains the commit IDs, platforms, hashes and accounting for this run.

## Recount both panels from the public archives

Run from the repository root on little-endian Linux. The analysis uses NumPy and SciPy. Plotting also needs Matplotlib. The 256-call Python solver uses the standard library. The example below uses the release tag `phase-slope-256-20261207`.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1
stats=python3
py=python3.13
study=experiments/phase_slope
work=$(mktemp -d)
assets=$(mktemp -d)
base=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/phase-slope-256-20261207
curl -fsSL --retry 3 "$base/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$assets/SHA256SUMS" "$study/results/SHA256SUMS"
while read -r digest file; do
    curl -fsSL --retry 3 "$base/$file" -o "$assets/$file"
done < "$assets/SHA256SUMS"
(cd "$assets" && sha256sum -c SHA256SUMS)
for file in "$assets"/*.zst; do
    plain=$(basename "$file" .zst)
    zstd -qdc "$file" > "$work/$plain"
done
"$py" -S -B -m experiments.phase_slope.history "$work"
cmp "$work/historical.json" "$study/results/historical.json"
"$stats" -B -m experiments.phase_slope.analysis "$work" confirm-a --lookup "$work/lookup-a.json"
cmp "$work/lookup-a.json" "$study/results/lookup-a.json"
"$py" -S -B -m experiments.phase_slope.check_lookup "$work/confirm-a.slopes" "$work/lookup-a.json" "$work/lookup-a-audit.json"
cmp "$work/lookup-a-audit.json" "$study/results/lookup-a-audit.json"
"$stats" -B -m experiments.phase_slope.analysis "$work" confirm-b --lookup "$work/lookup-a.json"
cmp "$work/lookup-confirm-b.json" "$study/results/lookup-confirm-b.json"
"$stats" -B -m experiments.phase_slope.audit "$work" confirm-a
"$stats" -B -m experiments.phase_slope.audit "$work" confirm-b --lookup "$work/lookup-a.json"
for p in confirm-a confirm-b; do
    "$stats" -B -m experiments.phase_slope.geometry "$work" "$p"
    cmp "$work/$p.json" "$study/results/$p.json"
    cmp "$work/$p-audit.json" "$study/results/$p-audit.json"
    cmp "$work/$p-geometry.json" "$study/results/$p-geometry.json"
done
"$stats" -B -m experiments.phase_slope.plot "$work" "$work/phase-slope.png"
```

`history` rebuilds the historical cases CSV from the archived trace and identity list. It checks every phase-zero prefix, both final observations and both gaps against the previous public measurements. The panel analysis independently calculates the raw secant ratios from the five recorded observations, verifies all eligible rows against the full ledger, and computes the joint two-width variance by center. The independent recount reads little-endian case words directly and recomputes absolute counts, paired changes, variances, confidence intervals and primary decisions. It applies the A lookup in B using a separate implementation.

## Regenerate the paid observations

The reference generator uses CPython 3.13.5. The native inspector requires GCC with OpenMP and OpenSSL 3. A full draw rebuilds a registry of 477,693,888 distinct binary64 centers. Source the preceding snippet or define the same directories. Keeping both full parameter streams uses 6,815,744,000 bytes. Each complete ledger has 512,000 groups and occupies 1,589,248,000 bytes.

```sh
"$py" -S -B -m experiments.phase_slope.prepare "$work"
cmp "$work/parameters.json" "$study/results/parameters.json"
"$py" -S -B -m experiments.phase_slope.build "$work/measure"
"$work/measure" trace "$work/historical.input" "$work/check.trace"
cmp "$work/check.trace" "$work/historical.trace"
for threads in 20 17; do
    out=$(mktemp -d)
    for p in confirm-a confirm-b; do
        "$work/measure" "$p" "$work/$p.params" "$out/$p" 0 32768000 "$threads"
        cmp "$out/$p.ledger" "$work/$p.ledger"
        cmp "$out/$p.slopes" "$work/$p.slopes"
    done
done
for p in confirm-a confirm-b; do
    "$py" -S -B -m experiments.phase_slope.reference "$work" "$p" 0 256000 511999 --workers 6
    if [ "$p" = confirm-a ]; then
        "$stats" -B -m experiments.phase_slope.targeted "$work" "$p" --workers 7
    else
        "$stats" -B -m experiments.phase_slope.targeted "$work" "$p" --workers 7 --lookup "$work/lookup-a.json"
    fi
    cmp "$work/$p-reference.json" "$study/results/$p-reference.json"
    cmp "$work/$p-targeted.json" "$study/results/$p-targeted.json"
done
"$py" -S -B -m unittest -q experiments.phase_slope.test_phase_slope
```

To regenerate the historical inputs directly, place the preceding release's decompressed `.witness` and both original `.params` streams in a directory and run `python3.13 -S -B -m experiments.phase_slope.history "$work" --extract "$previous"`. It verifies the previous input digests and takes every eligible strict linear opportunity and every threshold loss caused by its locked fine policy. The archived historical input and identity rows allow the new comparison to run without regenerating the previous registry. Run the full repository suite with `python -B -m pytest -q --import-mode=importlib`.

## Use the experimental policy

```python
from experiments.phase_slope import run

result = run("raw", lambda x: (x - 0.7)**2, (-16, 16), 256, phase=0.25)
print(result["x"], result["fun"], result["physical"], result["trace_sha256"])
```

The registered phases are 0, −0.25, +0.25 and +0.5. The available modes are `exterior` for the parent, `fine` for its preceding normalized-window extension, `raw` for the direct-ratio window, and `native` and `v` for the two last-point controls. Each policy spends up to 256 real evaluations through the public entry point. All benchmark cases used exactly 256. The compiled measurement shares a common 255-call prefix and pays each distinct final candidate once. The caller supplies only its objective and bounds.

## Binary records and ordering

The phase order is 0, −¼, +¼, +½. Within each phase the case order is linear, quadratic, ripple, each at width 0.015 then 0.06. Each center contributes 24 case words of two bytes.

* The first byte stores the original native and V success categories in bits 0–1 and 2–3 (0 misses 0.01, 1 reaches 0.01, 2 reaches 0.001). Bit 4 marks distinct final points, bit 5 is the curvature choice, bit 6 the veto and bit 7 the bilateral override.
* In the second byte bit 0 selects V for the exterior parent, bit 1 marks an eligible nonflat interval, bit 2 adds V under the previous fine rule and bit 3 adds V under the raw rule.
* Each ledger group contains 64 centers' 48-byte score rows followed by its 32-byte SHA-256. A center commitment begins with ASCII `spiral-opt/phase-slope/center/v1` and NUL, followed by the 104 parameter bytes. Append the signed quarter-step as one byte, cell number, two score bytes, 257 big-endian (x,y) pairs in measured order, and the sparse row when present, for each of its 24 cases. The last pair holds the V offer and repeats the native pair when the offer coincides. The group commitment begins with `spiral-opt/phase-slope/group/v1` and NUL, panel name and NUL, the first zero-based center as little-endian uint64, and 64 center digests in order.
* Every eligible case has a 104-byte little-endian slope row `<IBBBB12d`. Its header is center, phase index, cell, and the two case bytes. The 12 doubles are normalized ratio, raw ratio, left (x,y), best (x,y), right (x,y), long near (x,y), long far (x,y), in that order. Rows include threshold ties.
* The historical input has 105-byte rows with one cell byte followed by 13 little-endian parameter doubles. The trace contains four 178-byte records per row. Each holds both case bytes, the 32-byte prefix SHA-256, 12 little-endian geometry doubles (zeros for an ineligible case), two big-endian final (x,y) pairs then the two little-endian gaps. Original panel and center IDs are in the identity and CSV files.

## Inspect the two holdout misses

After unpacking the archives, this standard-library check finds every strict linear opportunity missed by the frozen A lookup on B, across all four phases. It reports the center index, shift, signed ratio and its nearest learned boundary. Both records lie one binary64 step below the same lower boundary.

```sh
"$py" -S -B - "$work" <<'PY'
import json
import math
from pathlib import Path
import struct
import sys

folder = Path(sys.argv[1])
table = json.loads((folder / "lookup-a.json").read_text())
ticks = (0, -1, 1, 2)
record = struct.Struct("<IBBBB12d")
missed = []
for center, phase, cell, code, flags, *g in record.iter_unpack(
    (folder / "confirm-b.slopes").read_bytes()
):
    parent, vertex = code & 3, (code >> 2) & 3
    if cell // 2 != 0 or parent >= 2 or vertex < 2:
        continue
    key = struct.pack("<4d", *g[8:12]).hex()
    low, high, _ = table[str(ticks[phase])][key]
    low, high = float.fromhex(low), float.fromhex(high)
    ratio = g[1]
    if low <= ratio <= high:
        continue
    assert math.nextafter(low, -math.inf) == ratio
    missed.append(center)
    print(center, ticks[phase] / 4, ratio.hex(), low.hex())
assert missed == [2947351, 28741449]
PY
```

The uncompressed panel parameter streams also allow a 256-call replay of either center. Read its 104-byte parameter record at offset `104 * center`, unpack it with `experiments.three_valleys.prepare.unpack_block` as `familiar`, and use `design.objective` with cell 0. At phase −0.25, running `exterior` and `v` gives parent gaps 0.12275267666979062 and 0.1234366627815694 for the two centers in order. Both V gaps are zero.
