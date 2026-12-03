# Analytic objective panel

Each objective is a scalar function on [−16, 16]. Its unique mathematical global minimizer is the signed block center `c`, with value −1. The evaluator can therefore compute the final optimality gap as the returned value plus one. The solver receives only a callable and its public settings. The center and generator parameters are available for offline scoring. All formulas below use real arithmetic for the characterization of the optimum and binary64 arithmetic in the evaluator.

## Generation and pairing

Use Python's private `random.Random` instance for each split. Seeds are 202612041701 (development), 202612041702 (holdout) and 202612041703 (transfer). The transfer split uses 128 blocks. `make_blocks(split,n)` starts each stream anew and produces the same first n blocks as a longer draw. Block IDs start at zero within each split. Regenerate a split as a whole or take an indexed prefix to preserve the intended case list.

For each block draw, in order:

1. Radius uniformly on [1,14], then sign uniformly from (−1,+1). Set c to their product.
2. Narrow side of the asymmetric well `h` uniformly from (−1,+1).
3. Distractor radius uniformly on [1.5,12]. Set its center d to that radius with the opposite sign to c. Then draw its scale s uniformly on [0.75,1.5].
4. True-well ripple amplitude a uniformly on [0.12,0.26], then angular frequency k uniformly on [4,8].
5. Smooth-family angular frequencies k₁, k₂ and k₃ independently uniformly on [0.35,0.75], [1.6,2.8] and [5,8] respectively.

Draw the full record once and reuse it for every family, width, method, solver seed and budget within that split. Use the same draw sequence on transfer even though the transfer families use only c. The center and distractor are at least 2.5 units apart. Centers span starting distances 1 to 14 and both signs, extending the earlier hidden-well panel's distance range of 6 to 12.

## Development and holdout families

All four families use widths w ∈ {0.015, 0.06, 0.24}; logical caps are 256, 512 and 1024. Define t = x − c, u = t/w, and b(x) = 1 − exp(−x²).

| Family | Objective value |
|---|---|
| `hidden` | min(b(x), u² − 1). A centered quadratic well crosses zero at c ± w. |
| `asymmetric` | min(b(x), (t/sₕ)² − 1), with sₕ = 0.5w when ht > 0 and 1.5w otherwise. The zero-to-zero span stays 2w; the side with the steeper slope is fixed per block. |
| `ripple_decoy` | min(b(x), u² − 1 + a sin²(ku), ((x−d)/s)² − 0.4). The periodic modulation is nonnegative and bounded by a. The broader distractor lies on the opposite side of zero and reaches −0.4, so a negative observation alone can reflect the distractor. |
| `smooth_multi` | −1 + 1.8t²/((4w)²+t²) + 0.34 sin²(k₁t) + 0.18 sin²(k₂t) + 0.09 sin²(k₃t). This globally smooth full-domain landscape has a finite positive distance penalty for each t ≠ 0. The nonnegative ripples have multiple spatial frequencies and all vanish at t = 0. |

For the envelope families, the broad background is nonnegative and the true quadratic reaches −1 only at c. Adding the ripple preserves this minimizer, and the distractor lies strictly above it. In the smooth family the distance penalty is zero only at c and all ripple terms are nonnegative. Width controls the scale of the true quadratic in the first three families. In the smooth family it controls only the distance-penalty scale, and the ripple wavelengths stay fixed. Therefore a given w does not imply the same capture interval across families.

## Held-out transfer families

These families are excluded from method selection. `TRANSFER_CELLS` consists of `flat_needle` at each of the panel's three widths and `rastrigin` at the single bookkeeping width 0.06.

| Family | Objective value |
|---|---|
| `flat_needle` | u² − 1 when abs(t) < w and exactly 1 everywhere else, including the boundary. The exterior is constant, and the function is discontinuous at the two boundaries. |
| `rastrigin` | t² + 10(1 − cos(2πt)) − 1. This is shifted one-dimensional Rastrigin with a vertical offset. The curve is smooth, all terms after adding one are nonnegative, and only t = 0 makes their sum zero. Width does not enter this formula. |

The flat needle has unique minimum −1 at its center by the same quadratic argument. The family names, parameters and exact predicates above determine the intended transfer tests.
