# Spiral Opt

Bounded one-dimensional optimization with preserved comparisons, paid evaluation
records and explicit experimental policies. Licensed under [Apache-2.0](LICENSE).

## Choose an entry point

| Purpose | Entry point | Scope and dependencies |
| --- | --- | --- |
| Use the currently adopted experimental final-point rule in one file | `spiral_vfinish.minimize` | Frozen flank-reopen rule 119; budget 256 and registered scout phases; Python standard library only |
| Use the independent grid/bracket solver | `spiral_bracket.minimize_bracket_1d` | Finite bounded 1D objectives, at least 256 requests; Python standard library only |
| Compare parabolic refinement schedules | `spiral_refine_schedule.run_schedule` | Requires `spiral_refine.py`; Python standard library only |
| Reproduce v0.18 and compare raw-value/session replay | `spiral_opt.minimize_compact_terminal_1d` | Original monolith; NumPy and SciPy |

### Copy the adopted experimental solver

Copy `spiral_vfinish.py`, `LICENSE` and `NOTICE` into your project. No experiment
directory, selection JSON, previous project directory or third-party package is
needed by this entry point.

```python
from spiral_vfinish import minimize

result = minimize(lambda x: abs(x - 0.7), (-16, 16), budget=256, phase=0.125)
print(result["x"], result["fun"], result["physical"])
```

The numerical path is frozen at the adopted **flank-reopen rule 119**. The later
`background_crossing` and `measured_v` studies retained that incumbent; their
rejected candidates are available in `experiments/` for comparison. This extraction
does not establish a new quality result or a global-optimality certificate. Its
measured adoption scope remains the registered synthetic 1D populations. The
budget is an upper bound: very narrow floating-point intervals can stop earlier.
See [the standalone contract and provenance](docs/standalone_vfinish.md) for the
accepted phases, trace-parity checks and update procedure.

The original v0.18 conclusions remain in [REPORT.md](REPORT.md) and
[DECISIONS.md](DECISIONS.md). Its numerical APIs and defaults are preserved.

## Alternating parabolic refinement

On fresh synthetic bounded 1D functions from six familiar families, the highest hit rates at both tested accuracy targets came from using up to four sampled valleys and twelve local evaluations per valley. After a paid, safeguarded quadratic interpolation, it takes one incumbent-preserving step before attempting interpolation again. Spare reservations buy additional grid midpoints. The two solver modules use only the Python standard library.

```python
from spiral_refine_schedule import run_schedule

result = run_schedule("p12-interleave", lambda x: (x - 0.7)**2, (-16, 16), 512)
print(result["x"], result["fun"], result["physical"])
```

Across 1,024 fresh parameter blocks from six familiar families, interleaving attained a normalized objective gap of 0.001 in **91.07%**, compared with **86.89%** when consecutive interpolations were allowed. Both averaged 597.33 objective calls across budgets of 256, 512 and 1,024. On 768 fresh blocks from four other families, the methods tied at the 0.01 target (96.74%). At 0.001, consecutive interpolation led 96.61% to 96.08%, with the difference confined to cusp-shaped wells. To use consecutive interpolation on the same geometry, choose `"p12-free"`. [Precision results by family (Japanese)](experiments/refinement_sweep/PRECISION_REPORT.ja.md)

The nine-stage experiment measured **2,774,016 runs on 8,256 distinct parameter blocks**, with 1,670,400,449 objective evaluations charged to the solvers and zero failed runs. This includes a 216-configuration screen, independent selections and a grid-phase replication. [Six design choices and the first five stages (Japanese)](experiments/refinement_sweep/REPORT.ja.md) · [Reproduction commands and raw data](experiments/refinement_sweep/REPRODUCE.md)

## Grid and bracket search

The standalone `spiral_bracket.py` accepts a deterministic finite scalar objective, a bounded interval and at least 256 requests. It lays down a uniform grid, then refines up to four sampled minima for twelve calls each. Enable midpoint infill to use spare evaluation slots when fewer than four candidate minima appear. The returned point is the best one actually evaluated.

```python
from math import cos, sin
from spiral_bracket import minimize_bracket_1d

def objective(x):
    return sin(2*x) + 0.5*cos(5*x) + 0.05*(x-2)**2

r = minimize_bracket_1d(objective, (-16, 16), max_requests=512, recycle=True)
print(r["x"], r["fun"], r["physical"])
```

The default `recycle=False, anchored=False` reproduces the four-bracket winner of the budget sweep. Set `anchored=True` to keep the best sampled point inside the refinement interval. The implementation uses Python's standard library. [Single-file optimizer](https://github.com/RyoSpiralArchitect/spiral-opt/blob/main/spiral_bracket.py)

## Experiments since the v0.18 archive

| Study | Result |
| --- | --- |
| [Measure a V on call 255 and use its height on call 256](experiments/measured_v/REPORT.ja.md) | Across 1,585,446,912 fresh cases, rule 576 added 46,198 strict hits on the primary straight-V grids and 35,029 on wells with independently varied amplitude and depth. Across all 54 conditions it lost 607,931 strict hits on net and recovered 0 of 84 primary residuals. The 256-call incumbent remains rule 119. |
| [Infer the last point from a background height and a V slope](experiments/background_crossing/REPORT.ja.md) | Across 1,358,954,496 fresh cases at 256 calls, the crossing recovered all 62 nominal straight-V residuals to a gap of 10⁻⁸ and added 4,346 strict hits on the three primary grids. Changing the background or well depth produced no strict straight-V gain in either panel. The joint protection and transfer test retained the incumbent. |
| [Reopen a declined V from four observed background points](experiments/flank_reopen/REPORT.ja.md) | At the same 256 evaluations, a rule locked before confirmation recovered 44,384 of 44,444 strict straight-V misses across two widths and three shifted grids. Across 1,258,291,200 fresh cases it preserved every incumbent hit at both tolerances. |
| [Choose the final point from four observations on a valley flank](experiments/valley_scale/REPORT.ja.md) | At 256 evaluations, the frozen rule recovered all 2,458 actionable strict straight-V misses on three previously unseen grids (6.50% of 37,824 residual misses). It also recovered 426 of 426 with a shallower competing valley and 96 of 96 in a paired background change. Every prior quadratic and ripple success survived at both tolerances in both independent panels. |
| [Move the scout grid and remeasure the long shoulder](experiments/phase_slope/REPORT.ja.md) | At 256 evaluations, a fixed slope ratio recovered all 2,991 remaining strict straight-V hits on the original grid and 0 of 6,666 on three shifted grids. A table fitted to the exterior observations on A recovered 3,325 of 3,327 on the shifted grids in B, preserving every quadratic and ripple hit at both tolerances. |
| [Measure the outward slope beyond the long shoulder](experiments/long_slope/REPORT.ja.md) | At 256 evaluations on 786,432,000 fresh cases, a small positive slope identified all 2,956 and 2,990 remaining strict straight-V opportunities. It kept every quadratic success. Ripple decoys lost one hit in each panel at 0.001 and three and four at 0.01, so both panels missed the joint adoption criterion. |
| [Look inside the valley before keeping the final V](experiments/inner_band/REPORT.ja.md) | At the same 256 calls on 629,145,600 fresh cases, five inner observations rescued 65.41% and 65.06% of the remaining strict linear losses. A narrow window on the exterior flat span rescued 92.00% and 91.71%, bringing cumulative recovery to 97.09% and 97.01%. Both retained every previous quadratic and ripple success. |
| [Extend only the shorter flat flank](experiments/short_flank/REPORT.ja.md) | Across 503,316,480 fresh cases at 256 calls, one extra short-side observation preserved every previous hit. Strict linear recovery stayed at 64.20% and 64.09%, with zero additional rescues. Narrow ripple decoys gained 10 and 19 strict hits. The primary linear improvement criterion was unmet in both panels. |
| [Use the length of the flat background to keep a final V](experiments/plateau_finish/REPORT.ja.md) | Across 251,658,240 fresh cases at 256 calls, requiring one flat interval of at least four estimated V half-widths on each flank rescued 6,836 and 6,828 additional strict linear hits. Cumulative recovery reached 64.1% and 63.6%. Every previous quadratic and ripple hit survived at both thresholds. |
| [Keep the final V when the exterior slopes agree](experiments/bilateral_finish/REPORT.ja.md) | At 256 calls, the locked rule recovered 6,584 of 15,671 and 6,766 of 16,047 strict linear-V losses on two fresh panels. It retained every previous quadratic and ripple win. Linear recovery reached 42.0% and 42.2%, below the registered 95% target. |
| [Use the two flank slopes and a quadratic vertex to veto the last V](experiments/veto_finish/REPORT.ja.md) | Across 209,715,200 fresh matched cases, the veto gained 213 and 231 strict successes over the curvature rule on the original four families. The separate 20% net-recovery test missed in both replications. On matched shape controls it gained 8 and 8 strict hits on quadratic wells and lost 24 and 30 on linear V wells. |
| [Use local curvature to choose the last point at 256 evaluations](experiments/local_ripple/REPORT.ja.md) | On 104,857,600 fresh matched cases, the rule gained 570 and 514 strict successes on the original families over the 512-only rule, all on narrow ripple decoys. It preserved every observed smooth-control success and the full cusp gain. Both independent panels passed the prespecified 90% net-recovery test. |
| [Use the three-valley exception only at 512 evaluations](experiments/budget_three_valleys/REPORT.ja.md) | On 52,428,800 fresh paired cases, the budget-specific rule gained 166 and 160 strict successes over the height gate on the familiar panels. It retained all cusp gains. Against the all-budget three-valley rule, it recovered 375 and 391 smooth successes and gave up 224 and 274 familiar successes. |
| [Reopen V when three separated valleys appear in the paid prefix](experiments/three_valleys/REPORT.ja.md) | At the same 256/512 budget, strict successes rose by 200 and 193 over the height gate in two new 10,485,760-case panels. Both 99% intervals were positive. The branch retained all cusp gains and lost 163 and 196 strict successes on two smooth three-well controls. |
| [Use exterior height and slopes to choose the last point](experiments/flank_height/REPORT.ja.md) | The gate recovered the historical familiar deficit of 128 strict successes and finished 11 above native. In two new familiar panels, it gained 477 and 427 over unconditional V and 39 and 19 over native. Only the first 99% interval against native excluded zero. On fresh cusps it retained all 1,831 additional V successes in each replication at the same budget. |
| [Use exterior slopes to choose the last point](experiments/flank_gate/REPORT.ja.md) | On two fresh familiar panels of 2,097,152 cases each, the slope gate gained 372 and 334 strict successes over unconditional V and finished 81 and 82 below native. It retained 99.19% and 98.80% of the cusp uplift in the two affine panels. Both 99% intervals for the retention margin included zero. |
| [Spend one last evaluation on a fitted valley bottom](experiments/affine_finish/REPORT.ja.md) | On two fresh 1,572,864-case affine panels, a three-point symmetric V finish gained 1,342 and 1,404 strict successes over fixed T4 at the same budget. Both paired 99% intervals were positive. Almost all the gain was on cusps. On the 524,288-case familiar check it lost 128 strict successes versus its parent. |
| [Correcting the decision with four calls left](experiments/gate_correction/REPORT.ja.md) | On 6,291,456 fresh paired cases, the locked correction retained 0.01 and gained 637 familiar and 496 affine successes at 0.001 over fixed T2. Against the previous gate it gained 18 familiar successes (99% interval crossed zero) and 31 affine successes (positive lower bound). On the same affine panel its strict deficit to fixed T4 narrowed from 38 to 7 cases. The joint superiority criterion was unmet. |
| [Choose a two- or four-call finish from observations](experiments/gate_sweep/followup/REPORT.ja.md) | The [first 166-rule study](experiments/gate_sweep/REPORT.ja.md) improved strict success on affine families only with a positive interval. A separate geometry-and-progress gate, frozen before 98,304 new blocks, retained 0.01 success and improved 0.001 versus fixed T2 by 0.00992 points (104 net hits) on familiar families and 0.03681 points (193) on affine families. Both paired 99% intervals exclude zero. |
| [When to stop probing gaps](experiments/terminal_sweep/REPORT.ja.md) | Across 1,605,632 runs, a two-call finish preserved the 0.01 gain. On the main independent panels it improved 0.001 success over its parent by 0.027 points on familiar families and 2.863 points on affine-transformed families. Both gains over the parent replicated. On the additional familiar panel the interval versus the older p12 reference crossed zero. Three or four calls gained a further 0.031–0.037 points on the affine panel. |
| [Allocating 48 calls after a fixed uniform scout](experiments/allocation_sweep/REPORT.ja.md) | Two sweeps (36 and 18 rules) and a fixed routing rule used 798,720 runs. On the final paired panels a relief-based rule raised 0.01 success from 70.56% to 70.90% on familiar families and 92.77% to 93.56% on transfer. At 0.001 it lost 0.82 points on transfer. All policies stayed below the prespecified familiar-family adoption margin of +1 point. |
| [Adaptive scout pilot and independent replication](experiments/adaptive_scout/REPORT.ja.md) | The pilot advantage of filling the widest scouting gaps did not replicate on 1,024 new blocks. Uniform scouting reached 70.64% and the widest-gap scout reached 70.30% at equal cost. |
| [Nine strategies across budgets and landscapes](https://github.com/RyoSpiralArchitect/spiral-opt/blob/main/experiments/strategy_sweep/REPORT.ja.md) | On 256 confirmation blocks, four brackets achieved the target in 88.53% of cases. Compact Spiral Opt achieved 59.09%, and a 50% grid scout followed by Spiral Opt achieved 62.28%. |
| [Midpoint infill and incumbent retention](https://github.com/RyoSpiralArchitect/spiral-opt/blob/main/experiments/strategy_sweep/INFILL_REPORT.ja.md) | On fresh blocks, midpoint infill passed its prospective criterion. On flat needles it raised target attainment from 78.99% to 80.56% and used 36 more calls on average. |
| [Frozen panel reproduction](https://github.com/RyoSpiralArchitect/spiral-opt/blob/main/experiments/frozen_reproduction/README.md) | Across 3,456 fresh Linux runs, all three modes agreed within each of the 1,152 paired groups. Against the original host, 1,151 groups matched both transcript hashes. All final points and values matched. |
| [Replay cost across request budgets](https://github.com/RyoSpiralArchitect/spiral-opt/blob/main/experiments/budget_replay/REPORT.ja.md) | On four additional functions at 2,048 requests with L-BFGS-B, compact replay missed the prespecified 2% speedup over raw-value sharing in all three macOS timing batches. |
| [Discovering a distant narrow well](https://github.com/RyoSpiralArchitect/spiral-opt/blob/main/experiments/hidden_well/REPORT.md) | At width 0.03 and 512 requests, a uniform grid discovered the well at all 16 centers. Spiral Opt discovered it in 16 of 48 runs across the same centers and three seeds. |
| [Passing the best grid point to the solver](https://github.com/RyoSpiralArchitect/spiral-opt/blob/main/experiments/scout_start/REPORT.md) | On 32 fresh centers at width 0.03, starting Spiral Opt at the best point from a 256-request grid reached the target gap in 52/96 runs. The same two-stage budget with a restart at zero reached it in 21/96. Both used 506 physical calls per run. |

The original 56 files are available at the [v0.18 import](https://github.com/RyoSpiralArchitect/spiral-opt/tree/882e6f8402833e560ae31e9405e60034cebec4c2). The supplied ZIP had SHA-256 `d1a3c336643afb28aee6fdc74a6238d137ce840a59a8ffaedce09aa5c749f3d9`. The reproduction's full request trace and per-run records are available in the [data release](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/frozen-reproduction-20261204).

## Use one file

Only `spiral_opt.py`, Python, NumPy and SciPy are needed at runtime. No baseline,
manifest, comparison script or previous project directory is imported.

```python
import math
from spiral_opt import minimize_compact_terminal_1d

f = lambda x: math.sin(2*x) + .5*math.cos(5*x) + .05*(x-2)**2
r = minimize_compact_terminal_1d(
    f, bounds=(-16.,16.), x0=0., max_requests=512, seed=0,
    polisher='contract_secant', reuse='tail', session_reuse=True,
    deterministic=True, objective_revision='immutable-objective-v1',
    requested_gap=1e-6,
)
print(r['x'], r['fun'])
print(r['n_requests'], r['nfev'], r['n_cache_hits'])
print(r['session_accounting']['executed_solver_calls'])
print(r['session_accounting']['replayed_sessions'])
print(r['quality']['status'])  # unverified, NOT a global certificate
```

`reuse='off', session_reuse=False` remain the defaults. `lbfgsb` remains the
polisher default. Replay requires raw sharing (`reuse='tail'`), an explicit
immutable deterministic side-effect-free objective contract and revision label.
No cross-run cache, concurrency or external callbacks into numerical state.
A new objective, map or settings need a NEW run/context. Frozen settings do not
prove objective purity or make mutable external data safe.

`n_requests` is the logical budget (including replayed requests), `nfev` is the
actual physical objective-call count. Saved work is NOT reinvested. Logical
iteration/gradient counts are not newly executed computations on a replay.
Actual solver calls and reused derivative diagnostics are reported separately.

## What changed

- Bind privately owned frozen numerical settings once at the final block.
- Compare only start x/f binary64 bits and the cap on each ticket.
- Require the SAME previous eligibility as v0.17: native success, below cap,
  no external verification, exactly unchanged global archive x/f.
- Check every raw source value before replay. Cache absence is a miss; corrupted
  cached values raise. Do not reuse partial or failed local computation as done.
- Batch the EXACT old query bytes into the hash and add ledger/counter deltas.
  No solver or backend call occurs on a replay.
- Keep private diagnostic references read-only while numerical work runs;
  detach nested output trees before the public API returns. Output copies are
  included in timing. The live algorithm never inspects those nested reports.

This is NOT simply a saved digest appended to another digest. The original
serialized x/f bytes are fed into both existing SHA-256 streams, preserving the
full logical transcript hash. Source raw-cache provenance remains inspectable.

Single-entry storage is sufficient for this tested final block: the archive is
monotone, settings fixed, and a different incumbent does not later revert.
No-op session reuse is not a proof of an optimum or requested accuracy.

## Reproduce

Measured environment: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0. Reproduction pins,
not a claim these are newest versions. Keep delivered outputs; work on a COPY.

```bash
python -m pip install -r requirements-dev.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests
python demo.py
python analyze.py
python replay.py
```

For an exact full rerun, archive `results/runs.jsonl.gz`, `query_traces.jsonl.gz`
and `completion.json` first. Keep manifest, manifest seal and freeze.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python experiment.py --run --workers 4
python analyze.py
python audit.py
```

`audit.py` requires the separately supplied all-query trace in `results/`.
The compact ZIP contains the finished trace audit and its checksum.

For the predeclared serial timing, archive `results/timing.json`, ensure no
experiments/audits are running, then:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python timing.py
```

Context creation, failed hits, full logical records, hashing and report copies
are inside each measured call. GC is enabled, one allowed CPU is selected when
supported, orders interleaved, no artificial delays. See timing.json for all raw
repeats and batch results. This is a host-specific implementation experiment.

## Package

- `spiral_opt.py`: runnable monolith, historical version string preserved for
  old logical result parity; new API version is COMPACT_REPLAY_VERSION=0.18.0.
- `baseline_v017/spiral_opt.py`: unchanged comparison source, not runtime dependency.
- `baseline/spiral_opt_v016.py`: inherited unit-test comparator only.
- `experiment.py`, `panel.py`, `analyze.py`, `timing.py`: frozen recipes.
- `audit.py`, `replay.py`, `tests/`: invariants and mechanical validation.
- `fixtures_v017.jsonl.gz`: 48 saved previous results for parity, not new samples.
- `manifest.json`, `freeze.json`: fresh parameters and in-session seals.
- `results/`: raw results, timing repeats and completed audits.

No fresh optimizer-quality score is claimed because every compared logical
trajectory is identical. Tests and source hashes are evidence within their scope,
not a formal equivalence proof. Do not infer cross-platform wall-time guarantees.

## Development checks

Run the complete test suite, including the experiment modules, from the repository
root. The import mode allows historical studies to retain their original test
filenames.

```bash
python -m pip install -r requirements-dev.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m pytest -q --import-mode=importlib
python -S -B -m experiments.measured_v.verify
```

[GitHub Actions](.github/workflows/check.yml) runs these checks on Python 3.12 and
3.13 for pull requests and pushes to `main`. The final command checks the recorded
source/result hashes and adoption records through `valley_scale`, `flank_reopen`,
`background_crossing` and `measured_v`. It does not download the large release
archives or regenerate the population experiments. Use each study's `REPRODUCE.md`
for those operations. Keep recorded studies intact when starting a new iteration.

## License

Copyright 2026 Ryo Higa and the Spiral Opt contributors.

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE)
for attribution. Separately installed dependencies retain their own licenses.
