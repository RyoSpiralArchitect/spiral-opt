# Hidden-well discovery on a bounded line

This prospective probe measures how often an optimizer leaves the basin containing its starting point and locates a narrower, deeper well. Its scope is one deliberately constructed family.

## Frozen panel

On the closed interval [−16, 16], let

    f(x) = min(1 − exp(−x²), ((x − c)/w)² − 1).

The first branch is nonnegative. The second reaches −1 only at x = c, so the unique global minimizer is c and its value is −1. A negative observation requires |x − c| < w. Gap ≤ 0.01 requires |x − c| ≤ 0.1w in exact arithmetic.

Draw 16 signed centers using a private Python random.Random(2026120418). For each center draw magnitude uniformly on [6, 12], then choose a sign from (−1, +1). Reuse each binary64 center for every width (0.03, 0.12, 0.48), logical request budget (128, 512), solver seed (0, 1, 2), and method. Each evaluation computes the literal formula above in binary64. The grid receives the bounds and budget. The optimizer receives a callable, starts at x0 = 0 and receives no center or width through its settings.

## Methods and accounting

1. Use the public minimize_compact_terminal_1d with contract_secant, tail value reuse, completed-session reuse, deterministic=True, and a constant revision label in each independent invocation. Other settings use their v0.18 defaults.
2. Evaluate exactly B evenly spaced points, left to right, including both endpoints, using −16 + 32i/(B−1) for i = 0,…,B−1. Neither even grid contains x0. Evaluate the grid once for each center, width and budget. Ties select the first minimizer.

Each arm has the same logical request allowance B. Count physical objective calls externally and compare them with API nfev. Record the consumed logical requests, physical calls and cache hits for each run. Include the grid count once per case even though its result can be paired with three solver seeds. Calls saved by caching are not reinvested. This design compares quality at matched logical budgets. Actual physical costs may differ.

## Endpoints and report

For each run record whether any physical call found a negative value (discovery) and whether the returned value satisfies f(x_best) + 1 ≤ 0.01 (near-optimal). Validate the returned value against the best observed physical value. Retain all center IDs, centers, widths, budgets, seeds, best locations/values, gaps and call counts. For each width, budget and arm, report counts and denominators, summed physical and logical calls, and the physical call range. The 48 solver runs per cell share 16 centers. The grid has 16 center-level rows per cell. Rates are descriptive for these centers. Repeated seeds and widths on the same center are paired measurements.

Run with a clean Python and the pinned NumPy/SciPy in requirements.txt. From the repository root:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -I experiments/hidden_well/run.py --output /tmp/hidden-well.json

The script writes one new JSON file after all 384 runs and internal accounting checks complete. An existing destination is refused. Preserve and report failures if any run aborts.
