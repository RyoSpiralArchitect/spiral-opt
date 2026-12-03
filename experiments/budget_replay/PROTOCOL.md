# Compact terminal replay across request budgets

The archived runtime comparison used 512 requests and seed 0. This follow-up tests whether the compact replay API saves at least 2% in full-call wall time over raw-value sharing at a 2,048-request budget with L-BFGS-B on four additional far-valley, fine-roughness functions.

## Design

Generate 16 blocks using the archived panel generator. Verify that blocks 0–11 match the original manifest. Select the `far_fine` function from each of blocks 12–15. Use solver seed 17, budgets 256, 512 and 2,048, and polishers `lbfgsb` and `contract_secant`. Run all 24 cases with three modes. The `values` control shares raw values, `heavy` is the v0.17 session replayer, and `compact` is the v0.18 session replayer. Preserve the original API defaults for bounds and start, request a gap of 1e-6, and declare the deterministic objective revision for each task.

First run the archived `experiment.one_group` with tracing on for each case. Across modes it checks the full logical record, physical callback ledger and digest, tail sessions and cache accounting. Across the two replayers it also checks solver work and oracle trace provenance. Require all 72 runs to pass and exhaust their individual budgets before timing. Store the per-mode counts and digests in `parity.jsonl`.

Time complete public API calls serially with tracing off and GC enabled. Run without overlapping study jobs on the timing host, with the numerical thread limits set to one. Record host load at the start and end. Background system and user activity can affect wall time. The driver applies the limits before importing NumPy and SciPy and pins its process to one allowed CPU on systems that support it. Use one warmup per case and mode and three batches of seven repeats per case and mode. Each batch shuffles case order, then independently shuffles the three modes within each repeat, using NumPy's generator seeded with 20261204. Keep the warmup and all 1,512 measurements in `timing.jsonl`. Check every call's logical and physical digests, counts and solver work against its traced counterpart outside the timed region. Preserve errors and partial rows on failure.

## Readout

Within each case and batch, divide the median compact wall time by the median values wall time. In the primary 2,048-request L-BFGS-B stratum, take the median of the four case ratios. The prospective timing signal requires this median to be at most 0.98 **in each of the three batches**. Otherwise report that the criterion was missed. At every budget and for both polishers, report compact versus values and compact versus heavy, using wall and process CPU time, median case ratios, ranges, faster-case counts and median absolute-time differences in milliseconds (compact minus control). Also report all cases pooled over repeats and per batch. Interpret these as host-specific implementation costs on four related synthetic tasks. This study uses equal logical trajectories and measures neither optimization quality nor a basis for changing a default.

## Run

From the repository root in an environment with the runtime dependencies installed, supply an unused output path.

```sh
python experiments/budget_replay/run.py --output experiments/budget_replay/runs/run-01
```

`run_config.json` records the generated parameters, source and protocol hashes, RNG settings, thread settings, affinity and environment. A completed run writes `summary.json`. Repetitions belong in a new directory so incomplete runs and all archived v0.18 results remain available.
