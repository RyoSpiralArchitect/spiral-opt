# Choosing a bounded 1D search strategy

The earlier study found a benefit from passing the best grid observation to Spiral Opt on 32 narrow-well centers. This sweep asks how much budget to spend on coverage and whether a short local search around sampled minima is enough. The experiment includes the previous 50% scout, two other splits, four bracket strategies, an unassisted solver and a grid. The global decision selects one strategy for all budgets and families. A per-condition leaderboard is descriptive.

## Frozen design

Use [-16,16] and caps of 256, 512 and 1,024 logical requests. Independently generate 128 development blocks and 256 confirmation blocks. Each block is used across all four families, three widths (0.015, 0.06, 0.24) and three budgets. A separately seeded transfer set of 128 blocks contains two additional families at the four family/width combinations defined in [the panel specification](PANEL.md). The block is the unit of sampling. A block shares its center and function parameters across budgets, widths, strategies and solver seeds. All 512 block draws have a fixed split. A cell is one family, width and budget combination.

- `compact` runs v0.18 with contract-secant polishing, tail reuse and completed-session reuse, starting at zero.
- `scout25`, `scout50` and `scout75` spend 25%, 50% and 75% of the budget on an endpoint-inclusive grid, then start a fresh compact run at its best point. Both stages are charged, including the repeated starting point.
- `grid` spends the whole budget on an endpoint-inclusive uniform grid.
- `bracket1_12`, `bracket1_24`, `bracket4_12` and `bracket4_24` reserve respectively 12, 24, 48 and 96 calls from the total budget. They use all remaining calls for the uniform grid. Rank discrete local minima by their observed value, breaking ties left to right and collapsing plateaus. For the top one or four candidates, apply golden-section search between neighboring grid points for up to 12 or 24 additional evaluations each. Stop a bracket when binary64 resolution precludes a fresh coordinate. Unused reservations expire. Every arm retains the best paid observation, including all scouting points.

Run each compact-based arm twice per block/cell with paired solver seeds 17 and 41. Each deterministic strategy is evaluated once. Methods take a scalar callable, bounds, budget and a seed and receive no generator parameters. Physical callbacks are counted independently, bounds and budget are checked, and the returned value is verified against the offline objective and its observed minimum. Offline scoring is excluded from the ledger. The cap is logical and common to all arms. Actual physical evaluations can differ and are reported. No timing endpoint is declared.

## Selection, confirmation and transfer

A success has final value at most 0.01 above the analytic global minimum of −1. Average the success indicators across solver seeds within each block and cell, then weight all blocks and cells equally. On development data, rank by success rate descending. Break ties by lower mean gap clipped to [0,1], then lower mean physical calls, then lexicographic strategy ID. Score precision is specified by the analysis implementation. The primary ranking uses the fixed mixture of 36 cells. The development comparison comprises 59,904 runs.

After the complete development ranking is recorded and committed, evaluate **only** the winner and these controls on fresh holdout and transfer blocks: compact, scout50, grid and bracket1_12 (deduplicated). Record the SHA-256 of the committed selection in both phases. Completeness, finite outputs and the budget ledger are required. Preserve failures and invalidate a positive decision on incomplete data.

For holdout, subtract the control's rate from the winner's rate within each matched block, averaging over cells. Bootstrap full blocks with replacement (5,000 replicates, seed 2026120411) and report percentile 95% intervals. The prespecified improvement criterion requires all of the following:

1. At least +5 percentage points over each of compact and scout50, with both lower interval endpoints above zero.
2. At least parity with the grid in the overall observed success rate.
3. At least −5 percentage points against scout50 in **each** of the four family-level averages.

The fixed bracket1_12 comparator quantifies how much tuning added over a simple grid and a single 12-call refinement. The decision rule concerns improvement over the compact-based search. For all comparisons, publish realized physical calls as well as the target rate. Also show unfavorable individual cells and continuous gap summaries to expose behavior hidden by the binary score. Transfer results are descriptive and cannot change the selected strategy or the holdout decision. Its four family/width combinations have equal weight, so the flat needle contributes three quarters and Rastrigin one quarter to its overall score.

## Physical-cost sensitivity

On the same 256 holdout blocks, restrict to nominal budgets of 512 and 1,024 and the two paired solver seeds. For each block, family, width, cap and seed, find the lower of the actual callback counts used by compact and scout50. Rerun the fixed winner with that lower number as its logical cap, retaining its independently counted physical callbacks. Each such run can use at most the number of physical evaluations already used by either comparator. Use a separate run for each seed even when a deterministic strategy receives the same cap twice. There are 12,288 paired reruns. Report target rates, paired block-bootstrap differences and physical counts. The 256-request condition is excluded because its realized callback count can fall below the supported route minimum. This sensitivity reuses the confirmation cases, and cannot alter selection or substitute for the primary gate.

## Reproduction

Use Python 3.13.5, NumPy 2.3.5 and SciPy 1.17.0, and set the numerical libraries to a single thread. From the repository root, choose a new directory on a filesystem with adequate space for both the raw files and the final summaries.

```sh
study=experiments/strategy_sweep
mkdir results-sweep
python "$study/run.py" dev results-sweep/dev.jsonl.gz --workers 4
python "$study/analyze.py" dev results-sweep/dev.jsonl.gz results-sweep/dev.json
python "$study/run.py" holdout results-sweep/holdout.jsonl.gz --workers 4 --selection results-sweep/dev.json
python "$study/analyze.py" holdout results-sweep/holdout.jsonl.gz results-sweep/holdout.json --selection results-sweep/dev.json
python "$study/run.py" transfer results-sweep/transfer.jsonl.gz --workers 4 --selection results-sweep/dev.json
python "$study/analyze.py" transfer results-sweep/transfer.jsonl.gz results-sweep/transfer.json --selection results-sweep/dev.json
python "$study/physical_check.py" results-sweep/holdout.jsonl.gz results-sweep/dev.json results-sweep/physical.jsonl.gz results-sweep/physical.json --workers 4
```

Each raw row records the split, block, family, width, cap, route, seed, best coordinate and value, paid physical evaluations, logical requests, cache hits and initial grid statistics. Per-split metadata records generator-block, protocol, source, selection and raw-file checksums. The original v0.18 optimizer is the reference implementation for the compact and scout runs.
