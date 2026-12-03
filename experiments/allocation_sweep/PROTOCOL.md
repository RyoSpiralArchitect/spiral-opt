# Spending the next evaluation after a fixed uniform scout

The prior adaptive-scout study changed the scout positions and kept the polisher fixed. Its pilot advantage for widest-gap splitting did not replicate on new blocks. Here every rule first pays for the identical B−48 endpoint-inclusive uniform grid. Only then may it spend 48 further calls on midpoint exploration and local polish. Each solver gets only the external interval, budget and callable; it receives no family, width, center, reference optimum or target. The control is the published `p12-interleave` implementation. Each arm calls the objective independently and returns the best point it actually observed.

## What varies

| Choice | Locked values |
| --- | --- |
| Minimum number of exploratory calls, paced through the 48 decisions | 0, 12, 24 |
| Consecutive polish probes without a strict decrease in the current valley before retirement | 2, 4, 8 |
| Which of the widest gaps to split | Space cuts across the original grid using bit-reversed interval order, or first prefer a lower observed endpoint in the same width class |
| Which active valley to polish | Lowest incumbent first, or least recently polished first |

The cross-product has 36 candidate rules. Width classes use interval width in units of the original nominal grid spacing rounded to a millionth. On step t (1 through 48), explore if the number of earlier exploratory calls falls below floor(t × minimum / 48), or if no eligible valley remains. Strict local minima and plateau representatives with a higher observed neighboring value can be polished. An entirely flat scout triggers exploration. An explored midpoint supplying fresh evidence can introduce a basin. At most four active valleys are tracked. Local proposals use the guarded parabolic vertex and incumbent-preserving contraction, disallow consecutive paid interpolations on the same valley, and retire a valley after 12 local calls or its stagnation threshold. The code frozen before the screen specifies indexing, floating-point ties, fallback probes, valley updates and eligibility. Archive the paid trace and decision digests for each candidate. The reference uses its original scheduled midpoint infill and polishing. Any measured gain over the control concerns the whole allocation rule, including how valleys are discovered and revisited.

## Panels and prospective decisions

Cases use the previously published deterministic bounded 1D objectives and random parameter laws. The familiar families are flat_needle, hidden, asymmetric and ripple_decoy. Transfer uses cusp, double_basin, chirp and edge_well with affine coordinate and value transformations, held out of selection in this study. Each panel crosses its four families with widths 0.015 and 0.06 and callback caps 256 and 512. Independently draw parameters per block. The same block and cell are paired across all tested methods. Each family, width, budget and block has equal weight.

| Stage | Seed | Blocks | Arms | Rows |
| --- | ---: | ---: | ---: | ---: |
| screen | 202612047101 | 256 | 36 rules + control | 151,552 |
| confirm | 202612047102 | 2,048 | locked rule + control | 65,536 |
| transfer | 202612047103 | 1,024 | same locked rule + control | 32,768 |

Score a hit when the normalized final objective gap (returned value minus analytic minimum, divided by positive value scale) is at most 0.01. The secondary hit threshold is 0.001. Among valid candidates on the screen, select by primary hits descending, then strict hits descending, mean gap capped at 1 ascending, then rule ID ascending. Freeze and publish the selected ID and its screen summary before either holdout. Do not select from confirm or transfer. Report errors, missing or duplicate cases, callback counts and numbers allocated to each action. Any unresolved numerical/accounting or coverage failure prevents promotion.

Confirmation requires at least +1 percentage point in primary hit rate versus the control, a strictly positive lower 95% endpoint, no familiar family losing more than 2 points, and identical actual callback counts for each pair. Separately, transfer must be within 1 point of or above control overall and within 5 points of or above it for every transfer family, with equal paired cost. Use a percentile interval from 5,000 paired whole-block resamples (seed 202612047111) for independent panels. No adjustment is claimed for descriptive family breakdowns. A positive confirmation establishes a result only on the tested distributions. Both gates are required to recommend the rule across both panels.

[Previous scout result](../adaptive_scout/REPORT.ja.md) · [Objective definitions](../refinement_sweep/CASES.md) · [Numerical control](../../spiral_refine_schedule.py)
