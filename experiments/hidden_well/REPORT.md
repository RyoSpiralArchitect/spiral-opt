# Finding and refining a distant well

At 512 logical requests and the narrowest width (0.03), the grid found a negative value at all 16 centers. Compact replay found one in 16 of 48 seeded runs, spanning 11 centers. Of those 16 discoveries, 12 reached a final gap of 0.01 or less. The grid reached that gap at 3 of its 16 centers. On this panel, locating the well and refining the answer gave different rankings.

| Width | Logical cap | Compact discovered | Grid discovered | Compact gap ≤ 0.01 | Grid gap ≤ 0.01 | Compact physical calls per run | Grid physical calls per run |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.03 | 128 | 5/48 | 6/16 | 0/48 | 2/16 | 122–126 | 128 |
| 0.12 | 128 | 18/48 | 15/16 | 3/48 | 4/16 | 122–126 | 128 |
| 0.48 | 128 | 33/48 | 16/16 | 31/48 | 8/16 | 120–126 | 128 |
| 0.03 | 512 | 16/48 | 16/16 | 12/48 | 3/16 | 506 | 512 |
| 0.12 | 512 | 41/48 | 16/16 | 39/48 | 7/16 | 506 | 512 |
| 0.48 | 512 | 48/48 | 16/16 | 48/48 | 16/16 | 506 | 512 |

At width 0.12 and budget 512, compact reached the gap in 39 of 48 runs and the grid in 7 of 16. At width 0.48 and the same budget both methods reached it in every run. The grid spacing at budget 512 is approximately 0.0626. The widest well therefore has an interval meeting the gap criterion of length 0.096, wider than the spacing.

Each cell uses the same 16 centers. Compact ran with three seeds per center. The deterministic grid ran once per center. Physical counts include evaluations requested by each method; the independent check of the returned location is outside both budgets. Discovery is any observed value below zero. The gap uses the known optimum of −1.

All 384 runs completed with the full logical allowance, and external objective-call counts matched the reported physical counts. The outcomes describe this synthetic family, these centers, bounds and settings. See [the frozen protocol](PROTOCOL.md) and [the per-run rows, cell totals, environment and source hashes](results.json).
