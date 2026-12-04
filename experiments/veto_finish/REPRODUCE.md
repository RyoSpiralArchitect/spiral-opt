# Reproduce the 256-call final-offer veto

The optional public solver uses only paid observations and the two already available proposals. The [rule](lock.py) was fixed before confirmation. The coordinate of the quadratic vertex is used as evidence to choose between the two existing offers. It costs no objective call.

```python
from experiments.veto_finish import run_locked

r = run_locked(lambda x: abs(x - 0.72), (-16., 16.), 256, capture=True)
print(r["x"], r["fun"], r["physical"], r["decision"]["final_offer"], r["trace_sha256"])
```

## Score and verify the archived experiment

Run from the repository root on the reference Linux x86-64 environment. For physical bit equality use CPython 3.13.5 and glibc 2.43. The separate NumPy/SciPy analysis used system Python (see the [execution receipt](results/run.json)). Set `py` and `stats` to those interpreters. The data release contains one archive per panel, including both matched shape controls. The center redraw checks the registered seeds and verifies the digests of all historical parameters.

```sh
set -eu
repo=$(pwd)
s=experiments/veto_finish
out=$(mktemp -d)
py=python3.13
stats=/usr/bin/python3
main='familiar-a familiar-b affine-a affine-b smooth-a smooth-b'
panels="$main shape-a shape-b"
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/veto-finish-256-20261204
"$py" -S -B -m experiments.veto_finish.prepare "$out"
for name in $panels; do
    curl -fL --retry 3 "$url/$name.bin.zst" -o "$out/$name.bin.zst"
done
(cd "$out" && sha256sum -c "$repo/$s/results/SHA256SUMS")
for name in $panels; do
    zstd -q -dc "$out/$name.bin.zst" > "$out/$name.bin"
done
OPENBLAS_NUM_THREADS=1 "$stats" -B -m experiments.veto_finish.analysis "$out"
"$py" -S -B -m experiments.veto_finish.audit "$out"
"$py" -S -B -m experiments.veto_finish.replay "$out" --workers 6
"$py" -S -B -m experiments.veto_finish.shape_examples "$out"
for name in $main parameters audit audit-blocks example-ids examples shape-examples replay; do
    cmp "$out/$name.json" "$s/results/$name.json"
done
for name in shape-a shape-b; do cp "$s/results/$name.json" "$out/$name.json"; done
"$py" -S -B -m experiments.veto_finish.shapes "$out" --recount
```

Every case uses the best paid value, measured against the known minimum and scale after the solver returns. For all nine arms the nested hit thresholds are 0.001 and 0.01. The independent recount reads complete center records, counts identical patterns, then reconstructs paired wins, losses, second moments, the recovery margin and the rare-event bounds with the standard library. Widths and budgets from the same center share one statistical unit. See the [frozen criteria](PROTOCOL.md).

## Physically regenerate all records

Build with GCC 15.2, GNU binutils, OpenMP and the OpenSSL 3 runtime. Both predecessor translation units are compiled from the published source. The new runner uses their physical forks, paid-value binary representation and curvature routine. It adds the six new features and the veto bit. The new optimizer has the same physical call budget as every other arm. In a shared comparison the physical work per case is the budget plus four fixed-tail calls and one V call only when its endpoint is distinct.

```sh
"$py" -S -B -m experiments.veto_finish.build "$out/measure"
for nproc in 16 13; do
    for name in $main; do
        domain=${name%-*}
        n=1048576
        if [ "$domain" = familiar ]; then n=5242880; fi
        "$out/measure" "$domain" "$out/$name.params" "$out/$name.rebuilt" 0 "$n" "$nproc"
        cmp "$out/$name.rebuilt" "$out/$name.bin"
    done
done
for name in shape-a shape-b; do cp "$out/$name.bin" "$out/$name.archived"; done
"$py" -S -B -m experiments.veto_finish.shapes "$out" --workers 6
for name in shape-a shape-b; do
    cmp "$out/$name.bin" "$out/$name.archived"
    cmp "$out/$name.json" "$s/results/$name.json"
done
"$py" -S -B -m unittest -q experiments.veto_finish.test_veto experiments.local_ripple.test_local
```

## Binary records

The six primary files have one three-byte record per cell in [the original order](../three_valleys/design.py), followed by a 32-byte hash per center. The 16-bit little-endian flags and valley-count byte inherit the [curvature study layout](../local_ripple/REPRODUCE.md). Bit 14 records a veto. Eligibility requires that bit 11 (curvature reopened the V) and bit 9 (distinct endpoint) are both set. The selected endpoint is V when bit 10 is set and bit 14 is clear. Bit 12 and bit 15 are zero. The 512 endpoints are compared on every record.

The physical SHA-256 begins with ASCII `spiral-opt/veto-finish/block/v1` and a zero byte, the 32-byte binary selection hash, the domain and a zero byte, a little-endian uint64 center index and the 13 little-endian parameter doubles. Append each previous curvature study's full physical case ledger, the new three-byte record, and six big-endian binary64 decision features in [metric order](geometry.py) when eligible. The previous ledger includes both measured tails, their original code and the measured curvature decision. Replay an individual center with `python3.13 -S -B -m experiments.veto_finish.replay "$out" --one familiar-a 0`.

The two shape-control files contain four cells per center in [shape order](design.py). The first byte of each cell packs four two-bit hit categories in native, V, curvature, veto order, least-significant first. Its second byte uses bit 0 for eligibility and bit 1 for a veto. Each center ends with a 32-byte hash beginning with `spiral-opt/veto-finish/shape/v1` and zero, binary selection hash, panel name and zero, center index, and parameter bytes. Each cell adds the four binary public solver trace hashes, then its two-byte code. The four solvers pay the objective independently in this diagnostic.

## Historical sweep

The published development [feature table](results/training/features.csv.gz) contains the 4,017 cases on which a veto could change at least one hit indicator. To extract the table from scratch, rebuild the six preceding `.params` and `.bin` files using the [curvature study instructions](../local_ripple/REPRODUCE.md), then pass that directory as `old_data`. To score only, copy the table into an empty directory and omit `--extract`.

```sh
"$py" -S -B -m experiments.veto_finish.training "$out/development" --extract "$old_data"
for file in features.csv.gz scores.csv.gz selection.json; do
    cmp "$out/development/$file" "$s/results/training/$file"
done
"$stats" -B -m experiments.veto_finish.audit_fit "$out/selection-audit.json"
cmp "$out/selection-audit.json" "$s/results/selection-audit.json"
```

The selection audit recalculates all 6,241 candidates using numeric arrays and verifies the exact rational tie-break order. The plot can be regenerated with `python3 experiments/veto_finish/plot.py` and Matplotlib.
