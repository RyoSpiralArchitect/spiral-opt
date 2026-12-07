# Reproduce the background crossing comparison

Start at the root of the checkout. Each public optimizer call takes exactly 256 objective evaluations. The preceding released solver, flank-reopen rule 119, is the reference. This study changes only the choice of its final point on a previously declined flat flank.

```python
from experiments.background_crossing import minimize, run
f = lambda x: abs(x - 0.3)
result = minimize(f, (-16, 16), budget=256, phase=0.125, capture=True)
print(result["fun"], result["physical"], result["trace_sha256"])
# Compare the same callback and phase with explicit choices.
old = run("parent", f, (-16, 16))
candidate = run("diagnostic", f, (-16, 16))
```

`minimize` follows the published joint [adoption decision](results/adoption.json). `run(604, ...)` requests the guarded crossing, `run(605, ...)` the halfway point and `run(606, ...)` the old V behind that identical gate. Rule 4 is the original unguarded crossing control. A result contains separate hashes for the ordered observations, the decision, and their combination.

## Recount the released observations

The published archives contain both prior development panels and both independent confirmation panels. Use a Python environment with NumPy and SciPy for array scoring, Matplotlib for the figure, and Python 3.11+ with zstd and GNU tar for the archive checks. The callback optimizer and independent integer audit use the Python standard library.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
assets=$(mktemp -d)
study=experiments/background_crossing
mod=experiments.background_crossing
py=python3.13
stats=python3
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/background-crossing-256-20261208
curl -fsSL --retry 3 "$url/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$assets/SHA256SUMS" "$study/results/SHA256SUMS"
while read -r digest name; do curl -fsSL --retry 3 "$url/$name" -o "$assets/$name"; done < "$assets/SHA256SUMS"
(cd "$assets" && sha256sum -c SHA256SUMS)
"$py" -S -B -m "$mod.verify" --archives "$assets"
for archive in "$assets"/*.tar.zst; do tar --zstd -xf "$archive" -C "$work"; done
ln -s dev "$work/guard-dev"
cp "$study"/results/*-history.json "$work/"
"$stats" -B -m "$mod.develop" "$work"
"$stats" -B -m "$mod.guard_select" "$work"
"$py" -S -B -m "$mod.audit" "$work"
for file in selection development guard-selection guard-development development-audit; do
    cmp "$work/$file.json" "$study/results/$file.json"
done
for p in confirm-a confirm-b; do
    "$stats" -B -m "$mod.score" "$work/first" "$p" "$work"
    "$py" -S -B -m "$mod.audit" "$work" --panel "$p" --folder "$work/first"
    for suffix in .json -audit.json; do cmp "$work/$p$suffix" "$study/results/$p$suffix"; done
done
"$stats" -B -m "$mod.eligibility" "$work/first" "$work" "$work/eligibility.json"
cmp "$work/eligibility.json" "$study/results/eligibility.json"
"$py" -S -B -m "$mod.adoption" "$work"
cmp "$work/adoption.json" "$study/results/adoption.json"
```

The first generation has identifiers 0–90. The second adds 91–630. Development includes every incumbent-declined status-4 offer from the two former confirmation panels. For each registered guard the crossing, midpoint and old V share exactly the same eligibility test. The fresh score records gross gains and losses, shared-prefix call counts, scheduled quarter panels, and the differences between terminal coordinates on the same gate.

## Re-run the objective

Use little-endian Linux with GCC, OpenMP and OpenSSL 3. Rebuilding the historical center registry requires substantial RAM. Regenerate the two prior parameter files and unpack the preceding raw archives according to the [parent study](../flank_reopen/REPRODUCE.md). Set `previous` to the directory containing the previous `confirm-a.params`, `confirm-b.params` and `first/` observation files. The parameter file for this study binds the first selection hash. The [run receipt](results/run.json) also records the public guard-selection hash and its verification time before the new draws.

```sh
mkdir -p "$work/rebuilt/dev" "$work/rebuilt/first" "$work/rebuilt/repeat"
"$stats" -B -m "$mod.history" "$previous" "$work/rebuilt"
"$py" -S -B -m "$mod.build" "$work/measure"
for p in confirm-a confirm-b; do
    "$work/measure" history "$previous/$p.params" "$work/rebuilt/$p.queries" "$work/rebuilt/dev/$p" 18
    cmp "$work/rebuilt/$p-history.json" "$study/results/$p-history.json"
    for ext in rows guards; do cmp "$work/rebuilt/dev/$p.$ext" "$work/dev/$p.$ext"; done
    "$stats" -B -m "$mod.reference" "$work/dev" "$previous/$p.params" "$p" "$work/$p-historical-examples.json" --previous --workers 3
    cmp "$work/$p-historical-examples.json" "$study/results/$p-historical-examples.json"
done
"$py" -S -B -m "$mod.prepare" "$work/rebuilt"
cmp "$work/rebuilt/parameters.json" "$study/results/parameters.json"
for stage in first repeat; do
    if [ "$stage" = first ]; then jobs=19; else jobs=16; fi
    for p in confirm-a confirm-b; do
        "$work/measure" fresh "$p" "$work/rebuilt/$p.params" "$work/rebuilt/$stage/$p" 12582912 "$jobs"
        for ext in groups rows guards; do cmp "$work/rebuilt/$stage/$p.$ext" "$work/first/$p.$ext"; done
    done
done
for p in confirm-a confirm-b; do
    "$py" -S -B -m "$mod.reference" "$work/first" "$work/rebuilt/$p.params" "$p" "$work/$p-groups.json" --groups 0 49151 --workers 3
    "$stats" -B -m "$mod.reference" "$work/first" "$work/rebuilt/$p.params" "$p" "$work/$p-examples.json" --workers 3
    "$stats" -B -m "$mod.symmetry" "$work/rebuilt" "$work/first" "$p" --workers 3
    for kind in groups examples; do cmp "$work/$p-$kind.json" "$study/results/$p-$kind.json"; done
    cmp "$work/rebuilt/$p-symmetry.json" "$study/results/$p-symmetry.json"
    cp "$work/rebuilt/$p-symmetry.json" "$work/"
done
"$py" -S -B -m "$mod.reference_parity" "$work/first" "$work/rebuilt/confirm-b.params" "$work/reference-parity.json" --workers 3
cmp "$work/reference-parity.json" "$study/results/reference-parity.json"
for p in confirm-a confirm-b; do cp "$work/$p.json" "$work/rebuilt/"; done
"$stats" -B -m "$mod.losses" "$work/first" "$work/rebuilt" "$work/lost-hits.json"
cmp "$work/lost-hits.json" "$study/results/lost-hits.json"
"$stats" -B -m "$mod.plot" "$work" "$work/recovery.png"
"$py" -S -B -m unittest -q experiments.background_crossing.test_background_crossing
"$stats" -B -m pytest -q --import-mode=importlib -p no:cacheprovider
```

## Binary formats and budget

Each 32-byte `.rows` record stores a little-endian center number, slot, parent category, old V category, a zero byte and six four-byte model records. The latter contain the first accepted window, three action bits, three packed two-bit outcome categories and one zero byte. Outcome categories 0–3 mean successively missing 0.01, attaining 0.01, attaining 0.001 and attaining 10⁻⁸. Each aligned `.guards` record contains four binary64 values for the clipped-V residual, quadratic residual, minimum smooth-model residual and flat short-flank length. A negative linear residual marks missing evidence. Full branch selection requires both the gate and an available terminal action. An unavailable action uses the incumbent coordinate.

Each fresh `.groups` record holds a 32-byte trace commitment and 54 × 7 little-endian unsigned 16-bit counts over 256 centers. The ordered center digest binds its 104-byte parameters, all 255 shared observations, native and old V terminals, parent routing, each eligible model's decisions and coordinates, guard features and each separately paid new endpoint. The 257 native/old-V ordered pairs use the inherited big-endian callback encoding. The optional list of additional diagnostic endpoints begins with a one-byte count followed by little-endian binary64 (x, y) pairs. The first Python reference encoded that final list in big-endian order. The [first failed check and corrected replay](results/reference-parity.json) locate the two affected records in the last checked group of B. Only distinct additional coordinates are evaluated by the comparison. Development and callback verifications and the complete repeat are counted separately. [Binary reader](data.py) · [Independent integer recount](audit.py) · [Callback and commitment reconstruction](reference.py)

The [eligibility counts](results/eligibility.json) follow each strict straight-V residual through the locked rule, from the incumbent route to the available height estimate, shape and span checks, and measured terminal gap. These descriptive counts are computed from the released streams.

The diagnostic midpoint uses the separately measured old V ordinate after the optimizer finishes. For each population the symmetry study replays all eligible old-V strict residuals up to 256, or 256 evenly spaced rows when there are more. The paired section remeasures the same nominal +⅛ centers and widths in all six landscapes even when the parent route changes. Its midpoint and four-point floor errors use the known synthetic minimum only for scoring. [Diagnostic implementation](symmetry.py)
