# Reproduce the short-flank sweep at 256 evaluations

The [registered grid and decision criteria](PROTOCOL.md) were published at [5ad9b3c](https://github.com/RyoSpiralArchitect/spiral-opt/commit/5ad9b3c417750c0bf7c1812f839e73d2f6a56427). The historical scorer followed at [0847708](https://github.com/RyoSpiralArchitect/spiral-opt/commit/08477081797ba16627335f73ca45766f8d7eb746). The [selected rule and ranking](results/training/selection.json) were published at [6e42798](https://github.com/RyoSpiralArchitect/spiral-opt/commit/6e42798c800a9f52e23a479cc8be0dfa5f35c30b) before either new parameter stream was drawn. The reproduction commands below use the completed study at the release tag.

The public solver accepts a deterministic scalar objective. The earlier protections run first. On an unresolved veto, the rule fixes the longer side using the two initial normalized spans. It tests a single interval on the long side and exactly two on the short side. These two short intervals require one further point from the paid history.

```python
from experiments.short_flank import run_locked

r = run_locked(lambda x: abs(x - 0.72), (-16., 16.), 256, capture=True)
print(r["x"], r["fun"], r["physical"], r["trace_sha256"])
print(r["decision"]["final_offer"])
```

## Recount the two new panels

Run from the repository root. The reference environment used GNU/Linux x86-64 and CPython 3.13.5 for objective evaluation. Statistics used NumPy and SciPy, and the figure used Matplotlib. Exact versions are in the [execution record](results/run.json). Two complete new registries occupy 8.72 GB on disk and the uncompressed group data occupy 1.11 GB. Generating the registries also verifies the preceding manifests and excludes repeated center coordinates.

```sh
set -eu
repo=$(pwd)
study=experiments/short_flank
py=python3.13
stats=/usr/bin/python3
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/short-flank-256-20261204
"$py" -S -B -m experiments.short_flank.prepare "$out"
for asset in confirm-a.bin.zst confirm-b.bin.zst historical-features.bin.zst; do
    curl -fL --retry 3 "$url/$asset" -o "$out/$asset"
done
(cd "$out" && sha256sum -c "$repo/$study/results/SHA256SUMS")
for p in confirm-a confirm-b; do zstd -q -dc "$out/$p.bin.zst" > "$out/$p.bin"; done
zstd -q -dc "$out/historical-features.bin.zst" > "$out/features.bin"
"$stats" -B -m experiments.short_flank.audit_training "$out/features.bin" "$out/training-audit.json"
"$stats" -B -m experiments.short_flank.analysis "$out"
"$py" -S -B -m experiments.short_flank.audit "$out"
"$py" -S -B -m experiments.short_flank.replay "$out" --workers 10
"$py" -S -B -m experiments.short_flank.residuals "$out" --workers 7
"$stats" -B -m experiments.short_flank.plot "$out"
for item in parameters training-audit confirm-a confirm-b audit-groups example-ids examples replay audit residuals; do
    cmp "$out/$item.json" "$study/results/$item.json"
done
```

The [independent tally](audit.py) decodes raw bytes using the standard library, reconstructs paired wins and losses, center-level second moments, 99% intervals, gates and example IDs for each family and width. The [public replay](replay.py) executes all seven callbacks separately for each cell of each prescribed 64-center group. The [residual replay](residuals.py) separately executes the locked public callback on every remaining strict linear opportunity and checks its final decision and observed normalized gap. The two widths at a center form a single cluster in each family estimate. Independent A and B have separate gates.

## Rebuild the two 256-evaluation measurements

Use GCC with OpenMP, GNU objcopy and OpenSSL 3 development files. The native runner verifies predecessor locks and their source digests. It physically evaluates the 255-point common prefix and each distinct last coordinate once. The seven strategies receive their corresponding 256 paid evaluations. The first complete native pass used 16 workers and the repeat used 13.

```sh
"$py" -S -B -m experiments.short_flank.build "$out/measure"
for workers in 16 13; do
    for p in confirm-a confirm-b; do
        "$out/measure" "$p" "$out/$p.params" "$out/$p.rebuilt" 0 41943040 "$workers"
        cmp "$out/$p.rebuilt" "$out/$p.bin"
    done
done
"$py" -S -B -m unittest -q experiments.short_flank.test_short_flank experiments.plateau_finish.test_plateau experiments.bilateral_finish.test_bilateral experiments.veto_finish.test_veto experiments.local_ripple.test_local
```

## Refit on the preceding panels

The [preceding data release](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/plateau-finish-256-20261204) supplies the historical case bytes. Extraction verifies both input and raw hashes, checks the prior recoveries and runs the public V and incumbent callbacks for every unresolved threshold disagreement. The feature audit above independently fits every rule using the first crossing of the required span and verifies the entire ranking and all 22,732 historical strict linear residual records. The full audit also reproduced byte for byte on macOS arm64 with Python 3.12.6 and NumPy 2.2.3. The distance-band section of the audit is a post-selection description of historical disagreements.

```sh
old=$(mktemp -d)
fit=$(mktemp -d)
previous=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/plateau-finish-256-20261204
"$py" -S -B -m experiments.plateau_finish.prepare "$old"
for p in confirm-a confirm-b; do
    curl -fL --retry 3 "$previous/$p.bin.zst" -o "$old/$p.bin.zst"
    zstd -q -dc "$old/$p.bin.zst" > "$old/$p.bin"
done
"$py" -S -B -m experiments.short_flank.extract "$old" "$fit" --workers 12
"$stats" -B -m experiments.short_flank.training "$fit"
for f in extraction.json scores.csv.gz historical-residuals.csv.gz selection.json; do
    cmp "$fit/$f" "$study/results/training/$f"
done
cmp "$fit/features.bin" "$out/features.bin"
```

## Binary layout and commitments

Each of the 655,360 groups in a panel contains 64 centers and occupies 848 bytes. Each center has six cells in family order (linear, quadratic, ripple), each with widths 0.015 then 0.06.

| Bytes, inclusive | Meaning |
| --- | --- |
| 0–383 | One previous bilateral case byte per cell, center-major. Bits 0–1 and 2–3 store the native and symmetric V success categories (0 misses, 1 reaches 0.01, 2 also reaches 0.001). Bits 4–7 store distinct final coordinates, curvature vote, veto request and bilateral protection. |
| 384–431 | Incumbent plateau protection bit for each cell, least significant bit first. |
| 432–815 | One actual short-side acceptance depth per cell. Zero keeps the incumbent's choice and two selects the V. |
| 816–847 | SHA-256 of the ordered 64 center commitments, with the group header. |

The center hash starts with ASCII `spiral-opt/short-flank/center/v1` and a zero byte, the 32-byte binary selection SHA-256, the panel name and a zero byte, the little-endian uint64 center index and 13 little-endian binary64 parameters. Append the [full preceding case ledger](../plateau_finish/REPRODUCE.md) for each cell followed by its one-byte short acceptance depth. Every remaining veto also appends a one-byte anchor status, a one-byte long-side identity and four big-endian doubles (initial long and short spans, then their normalized slopes). When the anchor is eligible, append 24 consecutive four-double short-side rows (span in its own half-widths, maximum absolute normalized slope, maximum normalized excursion from the short origin, maximum normalized excursion from the long-origin level). Missing rows use −1. The group hash uses the same prefix format with `spiral-opt/short-flank/group/v1` and the first center's index, followed by all 64 binary center hashes.

Each historical feature row occupies 841 bytes. Its 73-byte Python struct header `<BIBB32sBB4d` contains panel, center, cell, previous case byte, ordered 255-point prefix SHA-256, anchor status and side, and four initial measurements. The remaining 96 little-endian doubles store the same 24 short-side rows. For ineligible anchors these 96 entries all use −1. The [measurement source](measure.cpp), [reference geometry](geometry.py) and [public trace reconstruction](replay.py) define the byte order and normalization.
