# When to stop probing empty intervals and finish polishing

The previous study found that r-spread-steep-off beat the published p12-interleave reference at normalized objective gap 0.01 on two independent panels of each kind. On the affine-transformed panel its rate at 0.001 was lower in both validations. Here the shared scout and the early allocation rule are fixed. Each new run follows the paid r-spread-steep-off trajectory up to and including callback B−T. The only new decisions take place in the final T callbacks of budget B. The benchmark supplies only an objective, bounds, budget and fixed rule ID; minimizers and family labels belong to the scorer.

## Candidate rules

Cross T = 2, 4, 6, 8, 12, 16, 24, 32 with three finishing policies. Each runs with B = 256 and 512; the initial endpoint grid still consumes B−48 calls. A cutoff of zero is a test of parent fidelity, excluded from ranking. Each ordinary benchmark run pays its own physical calls.

- **Active** continues polishing the lowest already admitted valley without a mandatory exploratory step. Active tenures restart at the switch, preserving each valley's interpolation state. New admissions use the parent steepness test.
- **Reopen** reranks the observed local minima from all paid data at the cutoff. On nonconstant observations, take up to four using the incumbent's plateau convention. This can bring a shallow or previously retired valley back. Polish the lowest one, interleaving safeguarded parabolic probes with incumbent-preserving contractions.
- **Vertex** uses the reopened set but allows consecutive safeguarded parabolic proposals. It retains the same fallback contraction when a useful interpolation is unavailable.

Each terminal valley may take up to 16 paid polish calls per tenure. When no eligible valley or representable polish point exists, continue to explore the parent's widely spaced gaps; new observed dips can trigger polishing. A completely flat history starts without a target. Thus T counts calls with polishing priority, not guaranteed polish calls. Save actual terminal actions. The numerical source frozen before the screen defines exact binary64 proposals and tie-breaking.

## One developmental screen and two independent tests

Use the same functions, transformations, two widths (0.015, 0.06) and two caps (256, 512) as the [previous allocation study](../allocation_sweep/PROTOCOL.md). There are 16 conditions in each domain. Familiar families are flat needle, hidden well, asymmetric well and ripple decoy. The affine domain has cusp, double basin, chirp and edge well, with coordinate/value scale and shift varying by block. Both domains are represented during development. Holdouts use new centers and parameters from the same laws. The two independently executed controls on every condition are r-spread-steep-off (parent) and p12-interleave (legacy). All scores weight blocks and the 16 conditions equally within domain. A lower objective is better and a hit includes equality to the target.

| Stage | Parameter seed | New blocks | Arms | Scored runs |
|---|---:|---:|---:|---:|
| Screen familiar | 202612048101 | 512 | 24 rules + 2 controls | 212,992 |
| Screen affine | 202612048102 | 512 | 24 rules + 2 controls | 212,992 |
| Confirm familiar | 202612048103 | 8,192 | locked rule + 2 controls | 393,216 |
| Confirm affine (transfer) | 202612048104 | 4,096 | same locked rule + 2 controls | 196,608 |

**Selection.** At normalized gap 0.01 each eligible rule must have at least the legacy hit rate and be no more than 0.25 percentage points below the parent in each screen domain. Among eligible rules maximize the worst domain's strict (0.001) gain versus that domain's better strict control. Then maximize the mean of those two strict gains, mean 0.01 rate, and finally use ascending rule ID. If no candidate clears all four coarse constraints, first minimize the largest constraint shortfall, then use the same ranking and mark the fallback. Preserve all outcomes and commit the winner and measured screen summary to GitHub before starting either independent panel.

**Independent confirmation.** In each domain the chosen rule must retain the parent's 0.01 rate within 0.25 points (observed point difference), and beat the legacy solver at both 0.01 and 0.001 with a positive paired 95% lower endpoint for each. The strongest joint result additionally requires a positive paired 95% lower endpoint against the parent at 0.001. Report all component checks, differences from both controls and absolute rates at both thresholds, separately by domain. To claim the strongest outcome over both domains all of those component checks must pass in both independent panels. The 0.25-point screen/retention margin concerns the observed rate; also show the uncertainty in this difference.

Use percentile intervals from 5,000 whole-block paired bootstrap draws (seed 202612048111); the 16 correlated cases within a block move together. Keep actual callback counts identical for each matched condition, verify the ordered paid common prefix, and check recorded trajectories and finite best observations. Incomplete datasets or unresolved accounting errors invalidate a positive decision. Family, budget, cutoff-neighborhood and conditional action diagnostics are descriptive.
