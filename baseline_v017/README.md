# Spiral Opt v0.17: terminal computation reuse

Single-file research optimizer. The existing default core and all previous APIs
are unchanged. This version adds an OPT-IN replay of an exactly identical,
completed no-op local polishing session. It is not an optimality certificate.

**Decision:** raw-value sharing remains available. Whole-session reuse is an
experimental option, not a recommended speed default: local-solver calls fell,
but serial cheap-function timings were usually slower in the measured build.
Read [REPORT.md](REPORT.md) and [DECISIONS.md](DECISIONS.md).

## One-file use

Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0 were used. These are reproduction pins,
not a claim that they are the newest releases. No prior project folder is needed.

```python
import math
from spiral_opt import minimize_terminal_reuse_1d

f = lambda x: math.sin(2*x) + .5*math.cos(5*x) + .05*(x-2)**2
r = minimize_terminal_reuse_1d(
    f, bounds=(-16., 16.), x0=0., seed=0, max_requests=512,
    polisher="contract_secant",  # optional; default remains lbfgsb
    reuse="tail", session_reuse=True,
    deterministic=True, objective_revision="immutable-function-v1",
    requested_gap=1e-6,
)
print(r["x"], r["fun"])
print(r["n_requests"], r["nfev"], r["n_cache_hits"])
print(r["session_accounting"]["executed_solver_calls"])
print(r["session_accounting"]["replayed_sessions"])
print(r["quality"]["status"])  # unverified
```

On the supplied original demo: 512 logical requests, 506 backend evaluations,
6 raw-value hits, 2 executed local-solver calls and 2 replayed local sessions.
The saved final candidate and entire logical trajectory match v0.16.

`minimize_terminal_reuse_1d` defaults to `reuse="off", session_reuse=False`.
Replay requires `reuse="tail"`, an explicit deterministic flag and nonempty
objective revision. A new run starts fresh. Never use with random/time-varying
values, changing datasets or meaningful objective side effects. Determinism and
revision validity are caller promises, not verified properties.

## What happens on a replay

1. Compare exact start x/value and all numerical local settings (including unit
   map, contract, cap, method, FD configuration and requested gap).
2. Require a prior *native local success*, fewer requests than the cap, zero
   verification calls, and exactly unchanged global archive x/value.
3. Check that all stored transcript values are still in the run-local raw cache.
4. Bypass the local optimizer. Replay its transcript through the request ledger,
   restoring the local record, phase/counter deltas and end-of-session bookkeeping.
5. Retain the old schedule and stop at the same logical budget.

An improving, budget-limited or failed session never authorizes a whole-session
replay. Its already-paid raw values remain shareable. Native local success is not
accepted as global success. No proof or requested accuracy status is cached.

## Three accounts, not one overloaded nfev

- `n_requests`: old logical trajectory length, INCLUDING explicitly replayed entries.
- `nfev`: actual calls to the supplied objective.
- `session_accounting.executed_solver_calls`: actual local-solver invocations,
  including the common early session; `replayed_sessions` is reported separately.

`logical_result` preserves the old schema. Its `nfev`, phase counts, session offsets,
`njev` and local trace rows are logical quantities. They must not be interpreted
as freshly executed derivatives/iterations after replay. The new accounting adds
`executed_njev` and `reused_njev` for the inherited gradient diagnostic (not a new
count of every partly interrupted finite-difference operation).

With `trace=True`, replayed oracle rows carry `session_replayed` and
`source_terminal_session`. The original source physical evaluation remains in the
raw-cache provenance. No request, session or replica is disguised as a new sample.

Saved work is NOT reinvested. Different request caps are separate policies. Cache
hit loops still consume request allowance, so they do not get an infinite budget.
The implementation is serial and does not support external callbacks inside replay.

## Reproduce

Use a copy to preserve the delivered outputs.

```bash
python -m pip install -r requirements-dev.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests
python demo.py
python analyze.py
python replay.py
python plot_results.py
```

For full rerun move `results/runs.jsonl.gz`, `results/query_traces.jsonl.gz` and
`results/completion.json` out of the copy. Keep the source freeze and manifest.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py --run --workers 4
python analyze.py
python audit.py
```

`audit.py` requires the separately supplied full trace file. The compact archive
includes its completed audit and checksum. `replay.py` uses shipped 48 archived
v0.16 fixtures and mechanically selected new cases. No old large archives are
needed for normal reproduction. Run `timing.py` only without concurrent experiment
or audit work; native serial timings are descriptive, not speed guarantees.

## Files and scope

- `spiral_opt.py`: all old code plus new static extension; no exec/module embedding.
- `baseline/spiral_opt_v016.py`: old comparison implementation, never imported by runtime.
- `experiment.py`, `panel.py`, `analyze.py`: frozen experiment and aggregation.
- `audit.py`, `replay.py`, `tests/`: trace/provenance/budget/compatibility verification.
- `timing.py`: predeclared host-specific serial runtime diagnostic.
- `profile_diagnostic.py`: post-outcome profiling, kept separate from native timings.
- `results/`: cost and parity data, not a new optimizer-success leaderboard.

Single-file source preserves historical `__version__="0.15.0"` for old result
compatibility. `SESSION_REPLAY_VERSION` and the new API's top-level version are
`0.17.0`. Exact cache keys are conservative; proximity is not identity.
