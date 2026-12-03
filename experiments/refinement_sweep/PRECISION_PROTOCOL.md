# When should the solver stop proposing a fitted quadratic minimum?

The 512-block race selected four endpoint-grid brackets, twelve calls each, midpoint infill, equal allocation and safeguarded parabolic proposals. On the asymmetric family the race winner reached gap 0.01 in 87.8% of cases but gap 0.001 in 64.1%. Incumbent retention alone reached 88.4% at both thresholds. This finding from the race motivated a separate experiment. The original 216-candidate selection and five-stage decisions remain fixed.

Keep the race winner's grid geometry, recycling, ranking, contraction and twelve-call cap. Vary the number and timing of **actual paid parabolic proposals per bracket**. A safeguarded proposal that fails the numerical guards falls back to an anchored probe and consumes no interpolation allowance. The incumbent and the best paid observation are retained.

- Allow zero, one, two, four, eight or twelve paid parabolic probes per bracket.
- With a positive allowance, try interpolation whenever eligible, alternate with at least one anchored evaluation after a paid parabolic probe, or disable interpolation for the rest of the bracket after the first paid parabolic probe that fails to strictly improve its incumbent.
- A one-probe allowance makes the three scheduling rules equivalent. Canonicalization leaves 14 schedules. The zero-probe schedule is the previous combined method. Twelve unrestricted probes reproduce the first study's finalist. Retain the previous midpoint-infill golden method as an additional reference.

Use three fresh streams. Generate 384 tuning blocks and 1,024 confirmation blocks from the six familiar families with 48 cells, and 768 blocks from the four new affine-transformed families with 36 cells. Use the same distributions, normalizations and family-balanced weighting as the first study, with new seeds 202612046001, 202612046002 and 202612046003. This adds 2,176 distinct blocks. Each arm runs independently on its paid observations. Record normalized final gap, physical counts, scouting, infill, refinement, paid parabolic proposals and strict improvements by those proposals. Cases with numerical or accounting failures are ineligible for a positive conclusion.

On tuning, rank only the 14 schedules. Keep schedules whose strict (0.001) target rate is within 0.25 percentage points of, or above, anchor alone. Rank the eligible schedules by higher 0.01 target rate, then higher strict rate, lower mean physical calls, and schedule name. Commit the selected schedule before either verification run. Run the selected schedule and the three references (anchor, unrestricted parabolic, original midpoint infill) on each verification panel, deduplicating identical schedules.

The familiar-family confirmation rule requires all of the following:

1. At gap 0.01, the selected schedule is within 0.25 points of or above unrestricted parabolic.
2. At gap 0.001, the gain over unrestricted parabolic is at least one point and the paired 95% interval has a positive lower endpoint.
3. At gap 0.001, the rate is within 0.25 points of or above anchor alone.
4. At gap 0.01, the gain over the previous midpoint-infill method is at least one point and the paired interval has a positive lower endpoint.
5. Mean physical calls are at most one above previous midpoint infill.

Independently require the novel-family 0.01 rate to be within one point of or above unrestricted parabolic, and the 0.001 rate within one point of or above anchor. Report the two gates separately. For each target and comparator, report percentile 95% intervals from 5,000 paired whole-block resamples (seed 202612046011). All tuning and verification outputs, including unfavorable family responses, are retained.
