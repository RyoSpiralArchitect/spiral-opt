# Follow-up after the two width tests

The frozen main comparison and adoption criteria in [PROTOCOL.md](PROTOCOL.md) still apply unchanged. Before the new main A or B scores were available, both stress panels showed zero switches under 2007. On those panels, the unrestricted rule could have rescued 884 and 854 straight-V targets, with 664 and 628 strict losses across all families. This motivated one separate experiment.

## Prediction and competing explanation

If repeated slope levels are what the rule needs, unlabeled recalibration should restore high recovery at these widths. If the geometry itself has failed, learning two additional levels will be insufficient. This test assumes access to earlier tasks in the new domain. It cannot establish transfer to a single previously unseen function.

## Fixed design

* Retain 2007 unchanged. Reuse its original two scaled levels. Fit up to two additional scaled levels from the first 262,144 stress-A centers using exactly the original calibration algorithm. Supply only the center index and two slope measurements at an eligible decision to that algorithm. Publish the new calibration before running the additional cases. Do not select or refit parameters using the test panels.
* For A and B use indices [524288, 2621440) of their newly generated parameter streams. These 2,097,152 centers per panel are disjoint from all stress tests and new calibration inputs. They overlap the 54-condition main study at different widths. Count no additional independent centers in the overall total. The 18 stress conditions per center are unchanged. Each solver still has 256 calls.
* Compare the incumbent, frozen 2007, the union of the old and additional levels, and the same unrestricted switch as before. Report fitting-only levels separately as an ablation. Count all 18 slots and show each width separately. Repeat the additional comparison at a second worker count, check sampled traces and reconstruct changes with public callbacks.
* Call recalibration successful only if the union recovers at least 90% of all strict straight-V targets per width in both depth-only and independent conditions on each panel, with nonzero denominators, positive lower bounds of the 99% center-paired intervals in those two conditions per panel and zero individual losses at 0.01 or 0.001 across all slots. Report all losses at 10⁻⁸. Do not promote this follow-up as part of the main study.
