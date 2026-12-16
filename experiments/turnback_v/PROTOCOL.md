# A last-query return to the V near a response of −1/6

## Question and forecast

The [earlier observation](../measured_v/REPORT.ja.md) was 84/84 coincidences on selected strict misses. Predicted height subtracted from actual height, divided by the predicted drop, lay between −0.1665 and −0.1651. A separate historical control at −0.629 lost a quadratic success at 0.01. We predict that a narrow neighborhood of −1/6 can recover at least 90% of these primary misses on each of two new panels, without losing any individual incumbent success at 0.001 or 0.01. The location is an empirical hypothesis. We do not assume that it is invariant to changes of well shape or depth.

## Policy and controls

Keep flank rule 119's first 255 calls and its final offer. Compute the symmetric V of the first 254 observations using the preceding measured-V construction, allowing its coordinate to equal call 255. Require exact equality, a new observed minimum below the steep-line prediction, a finite negative response and a curvature-qualified updated V. Only if the new V differs from the incumbent's scheduled final point can anything change. When triggered, measure the updated V instead on call 256. The objective, phase, width, reference minimum, family and scoring tolerance are unavailable to the test for switching. Use just the observed prefix and the existing offers.

Control 0 is incumbent 119, control 1 is the preceding unrestricted negative-response rule. The 1,440 other rules use the closed interval [−1/6 − L/8192, −1/6 + R/8192]. Take each of L and R from {0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64, 96, 128, 256, 512} with at least one nonzero. For each interval test four shape requirements on the original 254-point stencil, in order.

1. No further restriction.
2. On each side the second and third neighbors are flat at the same common height above the minimum.
3. Condition 2 with the fourth and fifth neighbors on the side of the longer adjacent interval also at that height. A tie uses the left.
4. Condition 3 with those fourth and fifth neighbors on both sides at that height.

A missing required neighbor fails that check. Controls for interpretation are fixed at the symmetric radius 16/8192, both one-sided intervals of that radius and the intervals of the same total length just below and above the symmetric interval. These five location controls have no shape restriction and are never substituted for the frozen selection. Report the unrestricted negative rule and the symmetric radius sweep on the historical panels.

## Development

Use the preceding measured-V confirmation panels as historical development. Verify both whole parameter streams and the original published grade words. The previous kernel rejected coincident probes, so any potentially different success category requires the previous valid-probe flag to be clear and the curvature-V grade to differ from the incumbent grade. Re-evaluate the entire resulting subset and require agreement with both recorded grades. All other cases contribute zero paired changes at every tracked tolerance. Preserve the full population denominators, counts of grade-changing rows and an ordered trace commitment for the replay. The 84 historical strict residuals are development evidence.

The primary population is the same straight V on the three shifted grids (−⅜, +⅛, +⅜) and two widths. A target is a primary case missed by the incumbent at gap ≤0.001 which the curvature-qualified last V would attain. A window is eligible when it recovers at least 90% of the targets per panel with nonzero denominators, and loses zero incumbent hits on both protected tolerances over all 54 slots in both panels. Rank eligible windows by the largest minimum recovery fraction across panels, then the greatest pooled number of strict gains on all straight-V slots, then the greatest pooled coarse gains on those slots, then smaller L+R, smaller |L−R|, fewer extra shape requirements and smaller identifier. Use exact integer comparisons. If none qualify, retain 119 and lock one diagnostic by minimizing protected losses among windows meeting the recovery requirement (or among all windows if none meet it), then using the same ranking. Publish the selection before opening the new draws.

## Independent confirmation and adoption

Draw 16,777,216 new centers for each of A and B, seeds 202612160101 and 202612160102, excluding all 569,968,576 historical centers and all within-study duplicates. Each center receives all 54 cases in the same order as before, covering both widths, four nominal grids and five controlled landscape changes on +⅛. Keep each panel separate. Require the complete development gate and both independent panels individually. On each require at least one primary target, at least 90% recovery, zero lost incumbent hits at either protected tolerance in every slot and a positive lower bound of the paired two-sided 99% normal interval for primary strict gain. Aggregate each center's six paired differences before estimating variance. Report transfer, gross gains and losses and 10⁻⁸ separately. If any gate fails, retain 119. Never reselect on confirmation.

Measure both genuine last-position alternatives on the shared prefix, count the additional comparison queries separately, record per-group hashes of ordered observations and decisions, and retain every actionable negative response including tied grades. Repeat all fresh cases with a different worker count. Reconstruct terminal decisions on public Python callbacks, including first and last groups and changed cases. Recount from the archived data independently and publish failures with the positive results.
