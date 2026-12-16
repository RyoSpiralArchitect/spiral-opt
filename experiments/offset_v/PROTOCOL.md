# Can an off-position observation rescue a last V?

## Starting point and forecast

The current 256-call experimental solver is turnback rule 1478. In the previous depth-only straight-V diagnostic, 23,574 of 23,622 strict targets had the 255th point strictly inside the bracket but different from the first V prediction. Only 4,895 of those 23,574 improved the minimum on that call. The original cases and their examples motivated this study and are development evidence.

We predict that keeping the non-improving observations can recover a majority of the missed targets. A broad return to the updated V may destroy other successes. Test whether the actual discrepancy, position and a slope check permit a high-recovery switch without those losses. Repeated slopes may be specific to the generator. Include an uncalibrated comparison and fresh widths.

## What can change

Share all of the incumbent's first 255 calls and its final offer. Preserve all exact coincidences and prior switches. Consider changing only a distinct incumbent endpoint to the existing curvature-qualified symmetric V updated after observation 255. Require a valid symmetric V from the first 254 observations. Query 255 must be strictly inside its three-point bracket and differ from the predicted location. A missing or invalid observation leaves the parent in place.

Let b be the original low point, B its value, q the fitted V coordinate, m the steeper original flank magnitude, H the highest pre-probe value, and (x,Y) the actual 255th paid point. Measure position error |x−q| divided by the original bracket length and value error |Y−(B−m|q−b|+m|x−q|)|/(H−B). This evaluates the fitted V at x, including when x passes its vertex. Let s be the steeper adjacent slope magnitude at the updated minimum. The candidate can read only the paid points, inherited offers, domain bounds and the development calibration. No objective identity, test width, true minimum, reference answer, grade or tolerance for scoring is available to the policy.

## Sweep

Use the ordered list in [design.py](design.py). The parent is 0. Take the Cartesian product of eight inclusive position limits 2⁻⁷ through 1, the same eight error limits plus no error limit, and three choices of whether to require a new minimum, require no improvement, or allow either. For each, use no slope condition or one of five checks with relative tolerances 2⁻⁴⁶, 2⁻⁴⁰, 2⁻³⁶, 2⁻³², 2⁻²⁸, 2⁻²⁴, 2⁻¹⁶, 2⁻¹⁰. This gives 8,856 switches.

* Local compares s to m.
* Raw uses s times the search interval length. It depends on function units.
* Scaled divides the raw quantity by the difference between the observed maximum and the lowest external valley floor. Estimate external floors by the prior valley-scale quadratic rule, skipping the three neighbors on each side of the updated minimum. Missing scale fails the scaled check.
* Both and either intersect or unite the two calibrated tests.

For each calibrated quantity, use only its positive finite values at eligible switches in the first 262,144 old A centers. Quantize the binary mantissa to 24 bits with nearest rounding and retain the two most common bins with at least 16 distinct centers. Count each center once per bin and break ties by lower bin. Use the median of the observed values in each selected bin as its representative. Neither the slot nor outcome enters calibration. Calibration is fixed before scoring the development sweep.

## Development and selection

Reconstruct the first 2,097,152 centers of each old panel with all 54 slots and compare to the published per-group commitments. Separately replay every previous depth-only target including the 48 coincidences and verify the source grades. The targets overlap the development prefixes and are never added to their denominators. A target means an incumbent miss at gap ≤0.001 for which the curvature-qualified V would succeed, including cases failing a new gate.

Each candidate must preserve every individual incumbent success at gaps ≤0.01 and ≤0.001 in all 54 development slots and achieve at least 90% recovery per width on each panel for depth alone and for independently varied amplitude and depth. Also require 90% per width and panel on the complete historical depth targets. Require nonempty target sets. Rank by minimum recovery fraction over these groups, then total strict gains on all straight V slots, then fewer changed endpoints, then smallest ID. Use exact integer comparisons for recovery. If no eligible candidate exists, retain the incumbent and choose a diagnostic by minimizing protected losses among coverage-qualified policies (all if none), then the same ranking. Freeze this choice, the best uncalibrated choice and the best scaled-only choice before drawing either fresh panel. Retain the unrestricted switch, the same rule with and without requiring an improvement, without slope checking, and with its position and value limits removed as controls.

## Confirmation

Generate two fresh panels of 18,874,368 centers with seeds 202612160201 and 202612160202, excluding all 603,523,008 earlier centers and all duplicates. Use the same 54 conditions and 256 calls. For the first 524,288 centers per panel, also use 18 stress slots on the +⅛ grid with untrained widths 0.014 and 0.021, all three families and nominal, depth-only and independently changed landscapes. These paired cases add no independent centers.

Adopt only the previously eligible candidate. Require all eight fresh recovery checks (two panels, two conditions and two widths) at ≥90% with nonzero denominators, plus positive lower bounds on center-paired two-sided 99% normal intervals for strict gains in both conditions on each panel. Require zero individual incumbent losses at either protected tolerance across all 54 slots and across the 18 stress slots on each panel. Report 10⁻⁸ separately, including any regression, and show both gains and losses. Report transfer to unseen widths separately without requiring a positive gain there. Do not select again. The package defaults outside the experiment will remain unchanged.

Bind ordered paid traces, decisions and derived features to hashes. Count any distinct comparison endpoint separately. Repeat both new panels with a different worker count. Reconstruct sample groups and changed cases with the public callback, recount with an independent implementation and publish the frozen failures and results.
