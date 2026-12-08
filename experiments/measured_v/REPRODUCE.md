# Reproduce the measured V experiment

Each optimizer call pays for 256 observations. The experiment exposes the incumbent, the locked diagnostic, the control with the same 255th query, and a midpoint alternative. All four can be run on the same callback. The result records separate hashes for the ordered observations and for the decisions. The combined hash also binds the rule.

```python
from experiments.measured_v import minimize, run

def objective(x):
    return min(1.0, abs((x - 0.3) / 0.0125) - 1.0)

for rule in ("parent", "return", 575, "diagnostic"):
    result = run(rule, objective, (-16, 16), phase=0.125, capture=True)
    assert len(result["observations"]) == result["physical"] == 256
    print(rule, result["x"], result["fun"], result["trace_sha256"])
adopted = minimize(objective, (-16, 16))
```

Rule 0 follows the earlier flank rule 119. Rule 576 measures the full intersection, 575 measures the midpoint, and 568 always measures the displaced parent point last when the shared first-stage condition passes. The 604 comparator belongs to the preceding experiment. The [protocol](PROTOCOL.md), [frozen selection](results/selection.json) and [joint adoption decision](results/adoption.json) specify the transition from development to confirmation.

## Recount the public archives

Run from the repo root. Python with NumPy and either the `zstandard` package or Python 3.14's standard zstd reader can recount the confirmation archives directly. The following examples use GNU tar and Coreutils. Set `work` and `assets` to fresh directories.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
assets=$(mktemp -d)
study=experiments/measured_v
mod=experiments.measured_v
stats=python3
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/measured-v-256-20261208
curl -fsSL --retry 3 "$url/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$assets/SHA256SUMS" "$study/results/SHA256SUMS"
while read -r digest name; do
    curl -fsSL --retry 3 "$url/$name" -o "$assets/$name"
done < "$assets/SHA256SUMS"
(cd "$assets" && sha256sum -c SHA256SUMS)
"$stats" -B -m "$mod.verify" --archives "$assets"
tar --zstd -xf "$assets/development.tar.zst" -C "$work"
"$stats" -B -m "$mod.develop" "$work" "$work"
for name in development selection; do cmp "$work/$name.json" "$study/results/$name.json"; done
for p in confirm-a confirm-b; do
    cp "$study/results/$p.json" "$work/"
    "$stats" -B -m "$mod.audit" "$assets/$p.tar.zst" "$p" "$work/$p.json" "$work/$p-audit.json"
    cmp "$work/$p-audit.json" "$study/results/$p-audit.json"
done
"$stats" -B -m "$mod.adoption" "$work" "$work/adoption.json"
cmp "$work/adoption.json" "$study/results/adoption.json"
```

The compressed development archive includes all 54 conditions for 1,048,576 unselected centers on each prior panel and all 45,746 extracted historical challenge cases. The development ranking tests all 649 policies from these recorded outcomes. The independent audit reconstructs each condition's integer transition tables, the center-paired sums of squares and the four scheduled cumulative readings. For a separate scalar recount and fresh score reconstruction, use the original little-endian case words.

```sh
c++ -O3 -std=c++20 "$study/recount.cpp" -o "$work/recount"
for p in confirm-a confirm-b; do
    tar --zstd -xf "$assets/$p.tar.zst" -C "$work"
    "$work/recount" "$work/first/$p.codes" 14680064 576 > "$work/$p.counts"
    "$stats" -B -m "$mod.score" "$work/first" "$p" "$work/$p.counts" "$work/$p.json"
    cmp "$work/$p.json" "$study/results/$p.json"
done
```

## Generate new objective observations from the fixed seeds

Use little-endian Linux, OpenMP, GCC, OpenSSL and sufficient storage for the regenerated streams. The canonical generator here used CPython 3.13.5. Regenerate the previous study's parameter files and unpack its release ledgers with the [previous reproduction instructions](../background_crossing/REPRODUCE.md). Set `previous` to the directory containing those `confirm-*.params` and the previous `first/*.rows`. The registry checks preceding panel digests and rejects historical and within-study duplicate center values. The original run recorded the public selection digest before drawing the two new panels.

```sh
py=python3.13
out="$work/rebuilt"
mkdir -p "$out/challenge" "$out/dev" "$out/first" "$out/repeat"
"$py" -S -B -m "$mod.build" "$out/measure"
"$stats" -B -m "$mod.challenge" "$previous" "$out/challenge"
cmp "$out/challenge/challenge.json" "$study/results/challenge.json"
for p in confirm-a confirm-b; do
    "$out/measure" panel "$p" "$previous/$p.params" "$out/dev/$p" 1048576 19
    "$out/measure" challenge "$previous/$p.params" "$out/challenge/$p.queries" "$out/challenge/$p.cases"
    for ext in codes groups; do cmp "$out/dev/$p.$ext" "$work/dev/$p.$ext"; done
    for ext in queries cases; do cmp "$out/challenge/$p.$ext" "$work/challenge/$p.$ext"; done
    "$stats" -B -m "$mod.residuals" "$out/challenge" "$previous/$p.params" "$p" "$out/$p-historical-residuals.json" --old
    "$stats" -B -m "$mod.shared_probe" "$out/challenge" "$previous/$p.params" "$p" "$out/$p-historical-shared.json" --old
done
"$py" -S -B -m "$mod.prepare" "$out"
cmp "$out/parameters.json" "$study/results/parameters.json"
for pass in first repeat; do
    workers=19
    if [ "$pass" = repeat ]; then workers=16; fi
    for p in confirm-a confirm-b; do
        "$out/measure" panel "$p" "$out/$p.params" "$out/$pass/$p" 14680064 "$workers"
        for ext in codes groups; do cmp "$out/$pass/$p.$ext" "$work/first/$p.$ext"; done
    done
done
for p in confirm-a confirm-b; do
    "$py" -S -B -m "$mod.reference" "$out/first" "$out/$p.params" "$p" "$out/$p-reference.json" --groups 0 57343 --rules 576 568 575 --workers 3
    "$stats" -B -m "$mod.residuals" "$out/first" "$out/$p.params" "$p" "$out/$p-residuals.json"
    "$stats" -B -m "$mod.shared_probe" "$out/first" "$out/$p.params" "$p" "$out/$p-shared.json"
    for suffix in reference residuals shared historical-residuals historical-shared; do
        cmp "$out/$p-$suffix.json" "$study/results/$p-$suffix.json"
    done
done
"$py" -S -B -m "$mod.path_cost" "$work" "$work/path-cost.json"
cmp "$work/path-cost.json" "$study/results/path-cost.json"
"$stats" -B -m "$mod.plot" "$work" "$work/measured-v.png"
"$py" -S -B -m unittest -q experiments.measured_v.test_measured_v
"$stats" -B -m pytest -q --import-mode=importlib -p no:cacheprovider
```

## Outcome and commitment formats

Each `.codes` stream holds one little-endian 32-bit outcome word per center and slot in the published order. Its low 16 bits store eight two-bit grades, in order for the 254-call prefix, natural 255-call prefix, incumbent, early V prefix, old last V, halfway correction, full correction and rule 604. Grades 0–3 mean missing 0.01, attaining 0.01, attaining 0.001 and attaining 10⁻⁸ respectively. Bits 16–22 store the seven basic preconditions. The eighth is the union of tight slope support and equal caps. Bits 23–26 store distance and slope-balance levels, 27–29 the first accepted response window, and 30–31 whether the half and full positions are usable. The observation count and ordered outcomes can be audited independently. [Decoder](data.py) · [Integer recount](audit.py)

Each `.groups` record binds 256 centers. It contains the 32-byte ordered commitment followed by three little-endian unsigned 32-bit counts for distinct old final points, extra previous-study endpoints and extra early-probe or correction endpoints. Each center binds its original parameters, all original paid pairs, early geometry, probe ordinate, candidate positions and distinct counterfactual observations. The comparison shares identical calls across policies and pays separately for each diagnostic endpoint. Every single optimizer run keeps its 256-call budget. [Native comparison](measure.cpp) · [Genuine callback reconstruction](reference.py)

Challenge queries use eight bytes for the little-endian center index, slot, parent grade, old V grade and a zero byte. The corresponding `.cases` record appends the four-byte outcome. The residual diagnostics explicitly evaluate the old candidate to define the missed-success population. The supplemental shared-probe replay uses the value already observed at call 255 when both coordinates coincide. Its reported counterfactual calls are separate from each solver's budget. [Historical extraction](challenge.py) · [Residual replay](residuals.py) · [Shared probe](shared_probe.py)

## Compare the actual callback across operating systems

The development check uses the first 256 centers of preceding panel A. On each machine run the following from the same source revision using that machine's Python. The parameter file may contain the entire preceding A panel or just the first 26,624 bytes. Both scanners require every case word to agree with the released development data. They also write the locally reconstructed commitment and hashes of each diagnostic's actual ordered coordinates, ordinates and decisions.

```sh
python3 -S -B -m experiments.measured_v.callback_portability scan "$work/dev" "$previous/confirm-a.params" linux.rows linux.json --workers 2
# On the Mac use its Python and distinct output names.
python3 -S -B -m experiments.measured_v.callback_portability scan "$work/dev" "$previous/confirm-a.params" mac.rows mac.json --workers 3
# Place both tables on one machine for comparison.
python3 -S -B -m experiments.measured_v.callback_portability compare mac.rows linux.rows differences.json
python3 -S -B -m experiments.measured_v.callback_portability example "$previous/confirm-a.params" 7 23 example.json
```

The [observed portability check](results/callback-portability.json) includes the first failed Mac group comparison and representative binary64 differences. The compact word and the full trace commitment verify different properties. The canonical native generation and full repeat use the recorded Linux numerical environment.

## Reproduce the historical negative-response controls

After the fresh scores, a single additional rule and its unselected historical controls were fixed in a [separate protocol](COINCIDENT_CONTROL.md). Each previous panel contributes 4,096 consecutive centers immediately after the ordinary development interval. Supply the full previous parameter files so the published source digests can be checked.

```sh
for p in confirm-a confirm-b; do
    "$py" -S -B -m "$mod.coincident_control" "$previous" "$p" "$out/$p-controls.json" --workers 4
    cmp "$out/$p-controls.json" "$study/results/$p-controls.json"
    "$py" -S -B -m "$mod.control_examples" "$previous" "$p" "$out/$p-controls.json" "$out/$p-control-examples.json" --workers 3
    cmp "$out/$p-control-examples.json" "$study/results/$p-control-examples.json"
done
```
