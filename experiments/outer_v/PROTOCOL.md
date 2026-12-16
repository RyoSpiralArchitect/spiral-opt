# Which near-position returns are safe?

## Starting evidence and boundaries

The incumbent is [offset rule 2007](../offset_v/REPORT.ja.md). The last report found 326 further straight-V hits at 0.001 if an earlier rule 84 could also change the last point. It also found 1,060 lost incumbent hits at 0.01 and 1,268 at 0.001. The first historical examples inspected here included both a clipped outer flank and a change of steeper side. In one recovered V, the earlier steep slope was 80 and the updated steep slope was about 79.73. The earlier calibrated slope is therefore an explicit competing explanation. These historical panels are development data.

Share the entire incumbent through evaluation 255. Retain all of its switches including inherited decisions. Consider the updated V only for the remaining rule 84 cases. This requires a valid earlier bracket with a distinct interior measurement on call 255, improvement on that call, relative displacement ≤1/64, relative value error ≤1/32 and a distinct curvature-qualified terminal V. Do not query another point to form a feature.

## Observations

Compare the steeper side at the lowest observed point after calls 254 and 255. A tie is neither a strict flip nor a strict same-side result. At the updated low, let a ≥ b be the two outward slopes, and A and B the next observed slopes on the respective sides, measured outward. For exact ties use the left side as a. Extending an inner line one more interval gives a signed height residual. Divide it by that interval's length and by a to get (A−a)/a and (B−b)/a.

Use the ordered Cartesian product in [design.py](design.py). The parent is 0. The first switch, ID 1, takes every opportunity. The 30,870 switches vary three direction choices, seven limits on |A/a| (a flat outer interval corresponds to a normalized residual of −1), seven lower limits on (B−b)/a, seven limits on |B/a−1|, six lower limits on (a−b)/a and five choices of earlier slope check. All finite boundaries are inclusive. The latter either omits calibration or compares the earlier steep slope with the existing raw or scaled levels at 2⁻⁴⁶ or 2⁻²⁴. Use the same observed scale as the parent. Fit no new slope level. A missing scale fails that check.

## Development lock

Reconstruct every opportunity, including ties, from the two historical 54-slot panels and the two initial off-width panels. Match the archived grades, gate membership and reported totals. Use no recalibrated solver. A strict target here is a straight-V case within these opportunities in which 2007 misses 0.001 and the updated V succeeds. Coarse, strict and fine hits use the same three thresholds as before (0.01, 0.001 and 10⁻⁸). A loss is an individual incumbent success forfeited, even if the net is positive.

Require zero losses at all three thresholds in all four historical panels and at least one recovered strict target per 54-slot panel. Rank by highest worst-panel recovery fraction, then most pooled targets recovered, then prefer no earlier slope check, fewer active conditions, fewer changed points over the four panels and lower ID. Use exact fractions. If none qualify, retain 2007 and diagnose the least-loss positive-coverage switch (sum gross losses across thresholds and panels, then the same rank). Freeze the best geometry-only and calibration-only comparisons by the same rule, plus unrestricted, flip only, same side only, and the chosen switch with individual restrictions removed. The forecast is ≥90% recovery on each new 54-slot panel without losses. Do not rerank on fresh outcomes.

## Independent confirmation

Use two new sets of 20,971,520 centers, seeds 202612170101 and 202612170102. Rebuild the previous 641,271,744-center registry before drawing and reject all duplicates. Publish the choice before drawing either set. Test all 54 conditions. Also evaluate the 18 stress conditions at widths 0.014 and 0.021 for the first 1,048,576 centers per panel. These are paired subsets. No outcome, true width, known optimum, family or test index enters a policy.

Adopt only a development-qualified branch with ≥90% recovery of nonempty strict targets per main panel, positive lower bounds of the two-sided 99% center-paired normal intervals for the strict gain on straight V in each main panel and zero individual losses at all three thresholds in all main and stress slots. If a gate fails retain 2007. Distinguish the narrow target rate, gross all-case gains and losses and total hit rate. The new API is experimental and leaves previous solvers intact.

Reuse the verified native 255-point prefix and alternative endpoints. Record ordered hashes, count distinct comparisons separately, repeat all panels at a second worker count, check sampled trace groups and recompute every opportunity with public callbacks. Independently recount the selection and panel decisions. Publish rejected controls and failed gates as well as successes.
