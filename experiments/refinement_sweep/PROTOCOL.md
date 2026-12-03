# Fine-grained search for a bounded scalar minimizer

The preceding 1,024-block study selected a grid followed by up to four 12-call golden-section searches, recycling unused reservations into midpoint probes. Retaining the sampled incumbent helped thin needles but hurt some rippled decoys. This study varies six design decisions together and separately. All outcomes use paid black-box observations. Generator metadata and the analytic optimum are visible only to the scorer.

## Search space

| Decision | Values | Reason for varying it |
| --- | --- | --- |
| Number of local minima K | 1, 2, 4 | More valleys can protect against distractors at the cost of a sparser initial grid. |
| Nominal calls per valley R | 6, 12, 18 | The initial grid receives B−K×R calls. Extra local precision trades off against discovery. |
| Grid coordinates | Endpoint-inclusive uniform or half-spacing right shift of interior points with endpoints preserved | Vary the grid phase while keeping the number of paid points fixed. |
| Unused reservations | Expire or probe evenly spread midpoints before reranking | Gain coverage if fewer than K discrete minima appear. |
| Local step | Golden section, incumbent-preserving contraction, safeguarded parabolic interpolation, or conditional hybrid | Probe smooth curvature cheaply while retaining a fallback at flat, nonsmooth or ill-conditioned triples. |
| Distribution over selected valleys | Equal or rank-weighted | Shift some of the same local budget to better observed candidates. |

The interpolation step uses the three observed coordinates and values. It accepts a fresh interior quadratic vertex with a minimum and sufficient separation from the three points. Otherwise it takes the incumbent-preserving step. The hybrid chooses the parabolic rule when both initial shoulders are exactly equal and above the sampled minimum, otherwise golden section. Ranked allocation gives each selected bracket floor(R/2) calls, then assigns the rest using descending integer rank weights and largest remainders. For K=1 there is no unused reservation and ranked allocation is identical to equal. Canonicalizing both switches gives 24 one-valley, 96 two-valley and 96 four-valley configurations. All 216 are deterministic. [Exact numerical implementation](../../spiral_refine.py)

Four controls run on every relevant case. The principal incumbent is the shipped four-bracket midpoint-infill implementation. Another control enables both infill and incumbent retention. A third refines a single minimum with twelve golden-section calls. The library control uses B−48 uniform scout points and the same initial local-minimum ranking as the four-bracket incumbent, then calls SciPy bounded scalar minimization on up to four adjacent intervals (twelve calls each, xatol 1e−12). Each arm returns the best paid observation, and repeat callbacks are counted. Unused allowances expire according to the route. The common resource constraint is objective calls.

## Stage boundaries

All 4,032 parameter blocks are fresh and split by generator seed. A block supplies related functions, widths and budgets for paired comparisons. [Generator formulas, parameter laws and split seeds](CASES.md)

| Stage | New blocks | Design |
| --- | ---: | --- |
| Screen | 192 | All 216 canonical candidates and four controls on 12 cells (one width per family, budgets 256 and 1,024). 506,880 runs. |
| Race | 512 | Take the 12 highest-ranked candidates plus the top representative of each local rule if absent, retaining order and dropping duplicates. Compare on 48 cells with all four controls. Lock one global winner. |
| Confirmation | 1,536 | The winner and four controls on all 48 cells. |
| Transfer | 1,024 | The same winner and four controls on 36 cells from four unseen families: distant cusp, smooth competing basin, chirped valley and edge well. Affine coordinate and value transformations vary by block. |
| One-setting neighbors | 768 | On the six familiar families and all 48 cells, run the locked winner, every canonical candidate differing in exactly one of its six settings, and the four controls. Report paired differences. These data cannot select another winner. |

Commit the full stage protocol and numerical drivers before screen outcomes, the screen shortlist before racing, and the race winner before confirmation, transfer or neighbor runs. Use the archived JSON selection in each dependent command. Report dev-wide one-factor contrasts only for pairs whose other settings match. The full Cartesian search on a reduced screen panel may eliminate candidates that would perform well on the full distribution.

## Endpoints and decisions

A target hit has normalized final gap at most 0.01. Compute (returned value − analytic minimum)/positive objective gain. Clip tiny negative roundoff to zero within 1e−11. Report a secondary target at 0.001, mean gap capped at one, and mean physical evaluations. Give each family equal weight, and weight its width/budget cells equally, then average across blocks. The one-width Rastrigin family therefore receives the same aggregate weight as each three-width family. Rank eligible candidates by target rate descending, then capped mean gap, mean physical cost and stable configuration ID ascending. Controls do not compete for selection. There are no runtime or stochastic-noise claims.

For confirmation, require all four conditions: at least +1 percentage point in target rate over the shipped midpoint-infill method and a lower paired 95% interval above zero, no family more than 2 points below that method, target rate at least that of the previous combined method, and mean physical calls no more than one above midpoint infill. Independently assess transfer: lower paired interval above zero over midpoint infill and no new family more than 5 points below it. Report each requirement even if an aggregate improves. For confidence intervals, resample entire matched blocks 5,000 times with seed 2026120446 and use the 2.5th and 97.5th percentiles. Pairwise neighbor intervals are descriptive and unadjusted. Absolute rates across this study and earlier panels have different family weights.

The runner independently checks bounds, callback counts, phase ledgers, best value and the objective at the returned point. Any error or missing condition invalidates a positive adoption decision. Preserve failed runs. Publish raw numeric records, per-split checksums, the fixed configs, stage selections and all cell-level outcomes. A promoted opt-in entry point, if qualified, calls the exact locked configuration.
