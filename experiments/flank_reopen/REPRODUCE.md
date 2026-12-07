# Reproduce the 256-call flank comparison

The callback solver reads the first 255 observations and chooses the last point. Its default experimental entry point follows the decision in [adoption.json](results/adoption.json). The baseline is the preceding [integrated solver](../valley_scale/__init__.py). The [protocol](PROTOCOL.md) fixes the 286 rules, filters, ranking, held-out cases and gates.

## Use the experimental solver

```python
from experiments.flank_reopen import minimize

result = minimize(lambda x: abs(x - 0.3), (-16, 16), budget=256, phase=0.125, capture=True)
print(result["x"], result["fun"], result["physical"], result["trace_sha256"])
```

For a paired comparison, call `experiments.flank_reopen.run("parent", ...)` and `run("selected", ...)` with the same deterministic objective. Each receives its own 256 real callbacks. The result includes the ordered evaluations and decision hashes. The experiment measured scout shifts +¼, −⅜, +⅛ and +⅜ on the interval [−16, 16].

## Recount the release

Run from the repository root. The scorer uses NumPy and SciPy. The source and archive verifier uses Python 3.11+ and the zstd CLI. These commands use a POSIX shell and GNU tar. The committed [run receipt](results/run.json) records the tools and digests.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
assets=$(mktemp -d)
py=python3.13
stats=python3
study=experiments/flank_reopen
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/flank-reopen-256-20261208
curl -fsSL --retry 3 "$url/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$assets/SHA256SUMS" "$study/results/SHA256SUMS"
while read -r digest file; do
    curl -fsSL --retry 3 "$url/$file" -o "$assets/$file"
done < "$assets/SHA256SUMS"
(cd "$assets" && sha256sum -c SHA256SUMS)
"$py" -S -B -m experiments.flank_reopen.verify --archives "$assets"
for archive in "$assets"/*.tar.zst; do tar --zstd -xf "$archive" -C "$work"; done

cp "$study"/results/*-history.json "$work/"
"$stats" -B -m experiments.flank_reopen.develop "$work/dev" "$work"
for file in development diagnosis selection; do cmp "$work/$file.json" "$study/results/$file.json"; done
"$stats" -B - "$work/dev" <<'PY'
from pathlib import Path
import sys
from experiments.flank_reopen.audit import development
print(development(lambda name: (Path(sys.argv[1])/name).read_bytes()))
PY
for p in confirm-a confirm-b; do
    "$stats" -B -m experiments.flank_reopen.score "$work/first" "$p" "$work"
    cmp "$work/$p.json" "$study/results/$p.json"
    cmp "$work/$p-audit.json" "$study/results/$p-audit.json"
done
"$py" -S -B -m experiments.flank_reopen.adoption "$work"
"$stats" -B -m experiments.flank_reopen.residuals "$work" "$work/residuals.json"
"$stats" -B -m experiments.flank_reopen.paired "$work/first" "$work/paired.json"
for file in adoption residuals paired; do cmp "$work/$file.json" "$study/results/$file.json"; done
"$stats" -B -m experiments.flank_reopen.plot "$work" "$work/recovery.png"
```

## Regenerate the measurements

Use little-endian Linux, GCC with OpenMP, OpenSSL 3 and the tools above. The exhaustive center registry includes 494,471,104 earlier values and can require substantial memory. To reconstruct the previous four ledgers and the two corresponding parameter streams, follow the [preceding study's instructions](../valley_scale/REPRODUCE.md). Set `previous` to their directory. Both previous challenge panels use the prefix of their corresponding previous confirmation parameter stream.

```sh
mkdir -p "$work/rebuilt/dev" "$work/rebuilt/first" "$work/rebuilt/repeat"
"$py" -S -B -m experiments.flank_reopen.build "$work/measure"
"$stats" -B -m experiments.flank_reopen.history "$previous" "$work/rebuilt" confirm-a confirm-b challenge-a challenge-b
for p in confirm-a confirm-b challenge-a challenge-b; do
    case "$p" in *-a) src=confirm-a;; *-b) src=confirm-b;; esac
    "$work/measure" history "$previous/$src.params" "$work/rebuilt/$p.queries" "$work/rebuilt/dev/$p" 19
    cmp "$work/rebuilt/$p-history.json" "$study/results/$p-history.json"
    for ext in rows geometry; do cmp "$work/rebuilt/dev/$p.$ext" "$work/dev/$p.$ext"; done
done

"$py" -S -B -m experiments.flank_reopen.prepare "$work/rebuilt"
cmp "$work/rebuilt/parameters.json" "$study/results/parameters.json"
for stage in first repeat; do
    if [ "$stage" = first ]; then jobs=19; else jobs=16; fi
    for p in confirm-a confirm-b; do
        "$work/measure" fresh "$p" "$work/rebuilt/$p.params" "$work/rebuilt/$stage/$p" 0 10485760 "$jobs"
        for ext in groups rows geometry; do cmp "$work/rebuilt/$stage/$p.$ext" "$work/first/$p.$ext"; done
    done
done
for p in confirm-a confirm-b; do
    "$py" -S -B -m experiments.flank_reopen.reference "$work/first" "$work/rebuilt/$p.params" "$p" "$work/$p-groups.json" --groups 0 40959 --workers 3
    "$stats" -B -m experiments.flank_reopen.reference "$work/first" "$work/rebuilt/$p.params" "$p" "$work/$p-examples.json" --workers 3
    for suffix in groups examples; do cmp "$work/$p-$suffix.json" "$study/results/$p-$suffix.json"; done
done
"$stats" -B -m experiments.flank_reopen.missed "$work/dev" "$previous" "$work/development-misses.json"
"$stats" -B -m experiments.flank_reopen.missed "$work/first" "$work/rebuilt" "$work/confirmation-misses.json"
for file in development-misses confirmation-misses; do cmp "$work/$file.json" "$study/results/$file.json"; done
"$py" -S -B -m unittest -q experiments.flank_reopen.test_flank_reopen
"$stats" -B -m pytest -q --import-mode=importlib -p no:cacheprovider
```

The residual replay is descriptive. It substitutes the separately measured terminal height, then the known synthetic minimum, into the background check on missed cases. Only the height inferred from the 255 paid observations goes into the live decision.

## Read the streams

Each fresh `.groups` record covers 256 centers in parameter order. It contains a 32-byte SHA-256 commitment and 60 × 10 little-endian unsigned 16-bit counts. A group commitment binds ordered center commitments. Each center binds its 104-byte parameter record and all 60 cases in [design order](design.py). A case commits the slot, endpoint categories, decisions, evidence bits, ordered coordinate/value pairs, both terminal offers and the recorded geometry on the reopened route. The 255 shared evaluations and native terminal evaluation occur once, plus a vertex evaluation when the points differ. Identical terminal offers occupy both commitment positions.

The 12-byte `.rows` record is `<IBBBBI` (center index, slot, endpoint byte, previous status, zero padding, evidence bits). It covers every distinct V offer that passed curvature, triggered the veto and was declined by the previous flank tests. Outcome ties are included. Bits 0–1 of the endpoint byte give the native category and bits 2–3 give the V category. Category 0 misses 0.01, category 1 reaches 0.01, and category 2 reaches 0.001. Geometry records use `<IBBBB6d` on rows where the endpoint categories differ. The six values are the initial long and short lengths, their slope magnitudes, and the two-interval short-side length and slope. Missing entries carry the upstream sentinel. See [data.py](data.py) for the metric order and [reference.py](reference.py) for the byte-level commitment construction.

The [development archive and both independent panels](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/flank-reopen-256-20261208) contain the observations needed for the published paired comparisons. Exact evaluation traces at other cases can be regenerated from the parameter seeds using the public solver.
