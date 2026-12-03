# Starting Spiral Opt at the best scout point

At the primary width of 0.03, the scout-initialized solver reached the target gap in **52/96 runs (54.2%)**. Fresh Spiral Opt reached it in 17/96 (17.7%), and the same scout followed by a restart at zero reached it in 21/96 (21.9%). The center-weighted gains were **36.5 and 32.3 percentage points**, both exceeding the prespecified 10-point margin. Each of these arms used exactly 506 physical calls per run.

| Width | Arm | Negative value found | Final gap ≤ 0.01 | Physical / logical calls per run |
|---:|---|---:|---:|---:|
| **0.03** | C512 from zero | 17/96 | 17/96 | 506 / 512 |
| | G512 grid | 28/32 | 2/32 | 512 / 512 |
| | G256 → compact from best scout point | 53/96 | 52/96 | 506 / 512 |
| | G256 → compact from zero | 52/96 | 21/96 | 506 / 512 |
| **0.12** | C512 from zero | 67/96 | 65/96 | 506 / 512 |
| | G512 grid | 32/32 | 14/32 | 512 / 512 |
| | G256 → compact from best scout point | 96/96 | 96/96 | 506 / 512 |
| | G256 → compact from zero | 96/96 | 53/96 | 506 / 512 |

**Within-center comparison.** At width 0.03, passing the scout point improved the fraction of seeds reaching the target at 19 centers, tied at 9, and lost at 4 against C512. Against the reset split it improved at 12, tied at 20, and lost at 0. The gain held against both controls at the same 12 of 32 centers. At width 0.12 the corresponding counts were 19/13/0 against C512 and 26/6/0 against the reset split, with gains against both at 15 centers.

**What the scout contributed.** At width 0.03, G256 found the negative well at 15/32 centers, and reached the target gap at 3/32. Across three seeds, that gave both splits the same 45/96 discoveries before phase two. At the end the splits differed by one discovery (53 versus 52), but passing the scout point yielded 31 additional near-optimal runs (52 versus 21). At width 0.12 G256 found the well at all 32 centers and reached the target gap at 4. Starting the optimizer at the scout point then reached the gap in 96/96 runs.

**Post-hoc breakdown at width 0.03.** Conditioning on the shared scout result, at the 15 centers where the scout found the well, the seeded split reached the final gap in 45/45 runs and the reset split in 14/45. At the other 17 centers each split reached the gap in 7/51 runs. Thus the entire 31-run net gain occurred in cases where the scout had already found a negative point. This breakdown is descriptive and uses the same panel as the primary comparison.

Both split methods paid 256 physical requests for the scout. Their independent optimizer phase used 250 physical calls for 256 logical requests, including a paid first evaluation at its starting point. The best over both phases was retained. Every row's total and phase costs passed the external call ledger. Per-center comparisons use paired solver seeds and equal center weights. G512 ran once per center and width. The primary decision describes these 32 new centers, this objective family and these settings. The study did not measure wall-clock performance.

See the [frozen protocol](PROTOCOL.md) and [per-run observations, phase results, paired center gains and source hashes](results.json).
