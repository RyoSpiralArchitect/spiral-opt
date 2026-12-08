# Standalone final-point solver

`spiral_vfinish.py` contains the numerical path of the adopted flank-reopen rule
119. It is an explicit experimental API for deterministic, finite scalar
objectives on a bounded one-dimensional interval. Copy the file with the root
`LICENSE` and `NOTICE`; its runtime uses only the Python standard library.

## Contract

```python
from spiral_vfinish import minimize

result = minimize(
    lambda x: abs(x - 0.7),
    bounds=(-16, 16),
    budget=256,
    phase=0.125,
    capture=True,
)
print(result["x"], result["fun"], result["physical"])
```

The supported budget is the integer `256`. The registered phases are `-0.375`,
`-0.25`, `0`, `0.125`, `0.25`, `0.375` and `0.5`. Bounds must be finite and strictly
increasing, with a finite span `upper - lower`. The callback must return a finite
scalar; its exceptions propagate.

The returned `x` and `fun` are the best pair actually evaluated. `physical` counts
callback invocations on a successful run; `logical` has the same value. A run uses
at most 256 calls. When floating-point resolution prevents further refinement,
it may return earlier, matching the reference implementation. In particular, an
interval containing only two adjacent binary64 values can finish after the
208-point scout. Objective values are not cached across calls to `minimize`.

`capture=True` adds the ordered `(x, y)` observations. `decision`,
`evaluations_sha256`, `decision_sha256` and `trace_sha256` retain the reference
schema. On ordinary grids the first 255 observations are the reference prefix;
the last decision chooses the original offer or the fitted V point. A digest
identifies those recorded values and decisions. It is not an accuracy or global
optimality certificate.

The function accepts other finite 1D objectives, but empirical adoption was on
the registered synthetic populations. In particular, the background/depth
relationships used by its gates do not establish general transfer to arbitrary
backgrounds, noisy observations or different budgets.

## What was extracted

The reference source is commit
[`ba6eaa66a9015b9558fe4938674e2a1d71899679`](https://github.com/RyoSpiralArchitect/spiral-opt/tree/ba6eaa66a9015b9558fe4938674e2a1d71899679).
The comparator is `experiments.flank_reopen.run(119, ...)`, including its decision
and trace schema. Its [adoption record](../experiments/flank_reopen/results/adoption.json)
passed. The later [background-crossing decision](../experiments/background_crossing/results/adoption.json)
and [measured-V decision](../experiments/measured_v/results/adoption.json) both
retained this incumbent.

The standalone file embeds the adopted numerical settings and source provenance.
It does not read an adoption/selection JSON or load the experiment modules at
runtime. Comparisons, rejected policies, original numerical code and recorded
results remain in their original locations.

The inherited `package_check.py` still builds the frozen v0.18 inventory. It is
not a release builder for this standalone file.

## Verify the extraction

From the repository root with the development dependencies installed:

```bash
python -m pytest -q tests/test_vfinish.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m pytest -q --import-mode=importlib
python -S -B -m experiments.measured_v.verify
```

The extraction tests compare the full ordered binary64 observation stream,
returned incumbent, evaluation counts, decision and trace digests with the
reference on the same host. They include published rescue and protection
examples, all seven registered phases, bounded fresh cases, callback failures
and intervals near floating-point resolution limits. An isolated `python -I -S`
process receives only a copy of the standalone file, so installed project
modules, research JSON and third-party libraries cannot provide hidden runtime
dependencies.

Parity against a reference on the same host does not promise identical numerical
trajectories across operating systems or math-library builds. The measured-V
study records an [observed cross-platform difference](../experiments/measured_v/results/callback-portability.json).

## Continue iterating

Start a new study with its own protocol and records. Keep this frozen solver and
the research implementation available as paired comparators. A later adoption
can be extracted under a new explicit policy identifier after checking paid
observations, decision behavior and accounting against its own reference. Update
the embedded provenance and tests together; changing a selection JSON alone must
not silently change this standalone solver.
