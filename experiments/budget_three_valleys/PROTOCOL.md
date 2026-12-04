# Independent confirmation of the 512-only three-valley finish

The hypothesis comes from the [previous study](../three_valleys/REPORT.ja.md) at commit `57afa0c3d63644a8b15f7d2ef748624b06ede33a`. Treat its six panels and all preceding studies as historical. On its familiar 512-evaluation strata, the three-valley exception gained 72 and 51 strict successes over the exterior-height gate. On its smooth three-well control all observed losses occurred at 256 evaluations.

Lock one opt-in optimizer. At exactly 512 evaluations, apply the published three-valley rule (G). At 256, use the exterior-height gate (H). Other supported budgets use H and are outside this study. Both child solvers use the original paid observations, add no calls, and already choose between the native point (P) and the symmetric V. The dispatch takes only the declared budget and commits to the selected child and its observations. The public optimizer receives no panel identity, target, width, family, true minimum or parameters.

## Sampling and physical evidence

| Independent panels | Centers per panel | Cells per center | Seeds A, B |
| --- | ---: | ---: | --- |
| Familiar four families | 1,310,720 | 16 | 202612050801, 202612050802 |
| Affine four families including cusp | 262,144 | 16 | 202612050803, 202612050804 |
| Smooth three-well control | 262,144 | 4 | 202612050805, 202612050806 |

Each panel doubles the preceding sample size. Preserve the original distributions, family order, widths (0.015, 0.06) and budgets (256, 512). Reconstruct the 3,704,768 historical center values and check every new center against those and the other new draws. Evaluate the complete fixed sample in each panel. Preserve null and adverse comparisons. No reseeding, retuning, adaptive extension or choice between candidates after independent outcomes.

Reuse the published physical fork runner on new parameters. In each case, measure the identical B−4 prefix, both four-call tails and the distinct final V offer when applicable. Derive all seven paid trajectories from these observations: T2, T4, P, unconditional V, H, G and the new budget rule. Report physical fork calls and nominal per-arm cost separately. Preserve case codes and center-level commitments to all ordered observations. Add a panel-level commitment to each center's original physical digest and the bitmask of budget-rule V votes. In normal callback replay, compare the new arm with the correctly selected child byte-for-byte at both budgets, and verify the published six-arm physical commitment. Select 33 regularly spaced centers and up to 8 centers spread across every family/width/budget/threshold and direction of change against H, G and P.

## Decisions

For each panel separately, score the best paid point at normalized gaps 0.001 and 0.01. Retain per-case rescues and losses. For regular signed comparisons compute two-sided 99% intervals using the sample SD of per-center sums of hit differences and the normal quantile 2.5758293035489004, dividing by the number of cells per center. Show rate differences by budget and against both H and G, including familiar opportunities relinquished at 256. Do not pool A and B to decide success.

* In each familiar panel, require that the 0.001 lower bound against H exceed zero across both budgets and at 512. Also require a positive lower bound against unconditional V and a nonnegative lower bound against P across budgets. At 0.01 require a positive net against T2 and lower bounds against H and P above −0.01 percentage points.
* In each affine panel, require positive strict lower bounds for cusp against P and T4, and for all families against T4. For cusp, require a nonnegative lower bound for the paired margin (budget rule − P) − 0.99(V − P). At 0.01 require a positive net over T2 and lower bounds above −0.01 percentage points against both V and H.
* In each smooth panel, require the 0.001 lower bound against G across budgets to be positive. At 512 require a nonnegative observed net against H at each threshold and a one-sided 99% exact upper bound below 0.01% for the chance that a new center loses any H success across the two widths at that threshold. Use one binomial trial per center, with a loss on either width counted once. Use the Clopper–Pearson upper endpoint (at zero losses, 1 − 0.01^(1/n)). This bounds the average success rate lost per case as well. At 256, require physical identity with H in the callback replay and equality of every recorded outcome by construction.

Success for the proposed trade-off requires the registered conditions in all six independent panels. The two budgets answer different questions: the 256 outcome is fixed by construction, and 512 is the new empirical safety test on smooth wells. Report all individual conditions if the joint comparison fails.
