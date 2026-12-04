# Reproduce the independent 512-only three-valley experiment

The opt-in Python entry point selects the existing solver using only the supplied budget. Its result includes the child's policy, decision digest, paid observations digest, and a budget-specific decision and trace commitment. Other supported budgets use the exterior-height gate. The confirmatory study covers 256 and 512.

```python
from experiments.budget_three_valleys import run_locked

result = run_locked(lambda x: abs(x - 0.721), (-16, 16), 512, capture=True)
print(result["decision"]["selected_policy"], result["physical"], result["trace_sha256"])
```

## Redraw and rescore

Run these commands from the repository root. The physical replay used Linux x86-64, CPython 3.13.5 and glibc 2.43. The vectorized statistics used system CPython, NumPy and SciPy, whose versions appear in the [receipt](results/run.json). The parameter draw, public-callback replay and independent bitset recount use the Python standard library. Set `py` to the reference interpreter.

```sh
set -eu
s=experiments/budget_three_valleys
repo=$(pwd)
out=$(mktemp -d)
py=python3.13
panels='familiar-a familiar-b affine-a affine-b smooth-a smooth-b'
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/three-valleys-512-20261204
"$py" -S -B -m experiments.budget_three_valleys.prepare "$out"
for name in $panels; do
    curl -fL --retry 3 "$url/$name.bin.zst" -o "$out/$name.bin.zst"
done
(cd "$out" && sha256sum -c "$repo/$s/results/SHA256SUMS")
for name in $panels; do zstd -q -dc "$out/$name.bin.zst" > "$out/$name.bin"; done
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -B -m experiments.budget_three_valleys.analysis "$out"
"$py" -S -B -m experiments.budget_three_valleys.audit "$out"
"$py" -S -B -m experiments.budget_three_valleys.replay "$out" --workers 8
for name in parameters $panels audit audit-blocks replay; do cmp "$out/$name.json" "$s/results/$name.json"; done
"$py" -S -B -m unittest -q experiments.budget_three_valleys.test_budget experiments.three_valleys.test_three_valleys experiments.flank_height.test_height experiments.flank_gate.test_gate experiments.affine_finish.test_finish experiments.gate_correction.test_solver
```

The parameter generator reproduces the preceding six parameter files against their published SHA-256 values and checks center disjointness with all earlier studies and all new panels. Each raw case uses the [existing three-byte layout and physical block commitment](../three_valleys/REPRODUCE.md). At 256 the new arm takes bit 7 (the H vote). At 512 it takes bit 8 (the G vote). Physical evaluations for both options appear in the measured common prefix and endpoint forks. Each group summary contains the number of distinct final coordinates versus each child, both target hit counts, paired rescues and losses, and their center-level second moments.

The additional route SHA-256 starts with ASCII `spiral-opt/budget-three-valleys/routes/v1` and a zero byte, the panel name and a zero byte, and the 32-byte parameter-file SHA-256. Append, in center order, the 32-byte physical digest of that center and a little-endian uint16 bitmask. Each set bit means the selected child voted for V in that case; the physical endpoint guard may still return the native point. Case order is given by the previous study's `design.cells`. The public Python replay checks every paid pair for the selected arm against the proper fixed-tail or V trajectory and independently verifies the dispatch's nested decision and trace digests. To replay just one center:

```sh
"$py" -S -B -m experiments.budget_three_valleys.replay "$out" --one smooth-a 0
```

## Rerun every physical measurement

The exact same scalar numeric runner used for the preceding study is pinned in [run.json](results/run.json). Its inputs here are the six newly drawn parameter files. Build on Linux with GCC 15.2, OpenMP and the OpenSSL 3 runtime library. The following checks the complete regenerated raw data against the public archives.

```sh
g++ -O3 -std=c++20 -fopenmp -ffp-contract=off -fno-builtin-pow experiments/three_valleys/measure.cpp -l:libcrypto.so.3 -o "$out/measure"
for name in $panels; do
    domain=${name%-*}
    n=262144
    if [ "$domain" = familiar ]; then n=1310720; fi
    "$out/measure" "$domain" "$out/$name.params" "$out/$name.rebuilt" 0 "$n" 18
    cmp "$out/$name.bin" "$out/$name.rebuilt"
done
```

The [registered experiment](PROTOCOL.md) defines inference and acceptance. The smooth loss bound uses the exact one-sided 99% binomial upper interval for a center with a lost success on either width at 512 evaluations. The [independent recount](audit.py) checks the binomial tail equation and recomputes the signed paired intervals directly. The [comparison figure](results/budget-comparison.png) can be regenerated with `python3 experiments/budget_three_valleys/plot.py`.
