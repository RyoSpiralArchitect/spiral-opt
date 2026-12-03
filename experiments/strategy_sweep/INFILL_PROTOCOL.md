# A fresh test of infill and retaining the incumbent during refinement

**Origin.** In the first sweep, the selected four-bracket route lost to the single-bracket route on the transfer set. In its narrowest flat-needle case at 256 requests, the grid observed a negative value at 36 of 128 centers. In all 36 the final value equaled the grid value, and only two reached the target gap. The original golden-section step can put its first two probes on the same flat exterior, then discard the region containing the sampled minimum. Four-bracket runs can also leave up to 36 evaluations unused when the grid identifies fewer than four minima. These observations motivated the two changes below. The first transfer set informed their design.

**Fresh evaluation.** Take blocks 256–511 of the holdout generator and 128–383 of the transfer generator. None of these 512 centers was measured in the first sweep. Use the same four main families, three widths and three budgets as before, and the same four transfer family/width combinations at three budgets. The families in this follow-up have all been seen in the first wave. The 256 blocks per panel are paired across strategies and conditions. There is one deterministic run per cell and arm. The common cap is logical; track all actual callbacks, including any increase caused by infill.

**Strategies.** Start by comparing a new single-file public implementation of the fixed four-bracket rule to the frozen implementation, matching binary64 final coordinates/values and scouting records plus exact call counts on every case. This replay is a software check. Include these five arms in the comparison:

1. **fixed4** spends B−48 evaluations on an endpoint-inclusive grid and applies the original 12-call golden-section rule to the best four discrete local minima, or all available when fewer.
2. **infill** counts M selected minima (1–4) on that same initial grid. Spend up to 12(4−M) extra calls on midpoints of uniformly distributed grid intervals. Rank the minima of the sorted combined observations and refine at most M of them using the original 12-call rule.
3. **anchored** uses the fixed4 grid and allocation, then retains the best sampled point b inside each local interval. Probe on the longer side at a fraction (3−√5)/2 of its length from b. If the probe improves, move the opposing boundary to the old b and retain the probe. Otherwise contract the probed side and retain b. Ties in side length choose the left and ties in value retain the incumbent.
4. **combined** uses the infill allocation and anchored local refinement.
5. **fixed1** is the frozen single-bracket comparison, B−12 grid points plus up to 12 golden-section calls at the best discrete minimum.

Midpoint interval indices are floor((j+0.5)(n−1)/J), where n is the initial grid size and J is the requested number of midpoints. A point that cannot be represented distinctly is skipped. Infill does not expand the local-call reservation. Verification of returned objective values and the baseline implementation replay are outside method budgets. Track the original grid best, infill/solver costs, total physical evaluations and the best observed value.

**Decision.** Use the original 0.01 target gap. The primary transfer comparison is flat needle, averaging its nine width/budget cells equally within each block. The main-panel safeguard uses the mean of all 36 main cells. Bootstrap entire paired blocks (5,000 percentile draws, seed 2026120421). The infill gate requires at least +1 percentage point over fixed4 on flat needle, a positive lower 95% endpoint and a main-panel gain of at least −0.5 percentage points. The combined gate requires at least +5 percentage points over fixed4 on flat needle, a positive lower endpoint and the same main-panel safeguard. Use combined as the lead follow-up if it passes, otherwise infill if it passes, otherwise retain fixed4. Anchored alone and fixed1 are comparison arms. Report the combined-versus-anchored contrast even if infill adds little. Report misses, physical calls and the breakdown by whether the original scout found the narrowest flat needle at 256 requests. This is a cost-capped family-specific selection. The 61,440 measured runs and 12,288 mechanical parity checks are counted separately.

## Reproduce

From the repository root with the pinned first-wave Python environment, write to two unused output paths.

```sh
python experiments/strategy_sweep/infill_check.py results-sweep/infill.jsonl.gz results-sweep/infill.json --workers 6
```

The summary includes the suffix parameters, checksums, paired outcomes for the comparisons, bootstrap intervals, decision flags and the narrow-needle breakdown. The single-file optimizer itself requires only Python's standard library.
