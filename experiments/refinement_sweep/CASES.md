# Cases and scoring

For every arm, the target is a normalized final gap at most 0.01. The normalized gap is (f(x) − m) / g, where m is the known mathematical minimum in the objective's external units and g is its positive value scale. Each stage draws fresh blocks from a separate fixed pseudorandom stream. A block carries all of its parameters unchanged across every family, width, budget and route. The solver receives the external bounds and a callable. Generation parameters, known minima and normalization factors are for analysis only.

| Split | RNG seed | Blocks | Cells per block |
|---|---:|---:|---:|
| Screen | 202612045001 | 192 | 12 |
| Race | 202612045002 | 512 | 48 |
| Confirm | 202612045003 | 1,536 | 48 |
| Transfer | 202612045004 | 1,024 | 36 |
| Neighbors | 202612045005 | 768 | 48 |

Together the five streams supply 4,032 distinct block centers. Neighbors is a separate diagnostic stream sharing the race/confirm family, width and budget law.

## Repeated families on new blocks

Screen, race, confirm and neighbors call the previous [strategy sweep panel](../strategy_sweep/PANEL.md) implementation directly. They keep its binary64 arithmetic, fixed interval [−16, 16], minimum m = −1, and g = 1. The family order is hidden, asymmetric, ripple_decoy, smooth_multi, flat_needle, rastrigin. Screen assigns them widths 0.015, 0.06, 0.06, 0.24, 0.015 and 0.06 respectively, at budgets 256 and 1024. Race and confirm cross the same six families with widths 0.015, 0.06, 0.24 and budgets 256, 512, 1024. Rastrigin is width-independent and included only once at the 0.06 label.

## Randomization

For each split, instantiate Python's random.Random with the seed above, once at the start. For IDs 0 through n−1 inclusive draw, in order:

1. Draw radius uniformly on [1,14], then sign uniformly from (−1,+1). Their product is the latent center c.
2. Draw the asymmetric narrow side from (−1,+1), then the distractor radius uniformly on [1.5,12], and define d as that radius with the sign opposite c.
3. Draw the distractor scale on [0.75,1.5], the ripple amplitude on [0.12,0.26] and the ripple frequency on [4,8], all uniform.
4. Draw three smooth frequencies uniformly in sequence, from [0.35,0.75], [1.6,2.8] and [5,8].

Only on transfer, after these base draws for each block:

5. Draw a uniform variate on [0,1) for the edge type, then draw e uniformly on [0.1,1.75] on every block. If the variate is below 0.25, set e = 0. Otherwise keep the drawn e.
6. Draw chirp rate k′ uniformly on [0.08,0.30], translation a uniformly on [−20,20], then coordinate scale s = 2^U with U uniform on [−2,2].
7. Draw value shift h uniformly on [−4,4], then value gain g = 2^V with V uniform on [−3,3].

Selection and confirmation center draws use different seeds from the previous studies. The benchmark weights blocks and families equally. Within a family its width/budget cells receive equal weight. Rastrigin supplies three of 48 raw cells in race, confirmation and neighbors, and one sixth of the family-balanced endpoint. Transfer gives each family nine cells. Budgets and widths within a block are paired observations.

## New transfer objectives

Use latent coordinate z ∈ [−16,16] and width w ∈ {0.015, 0.06, 0.24} for every transfer family. All have minimum −1 in latent units. In external units x = a + sz, f(x) = h + gF(z), m = h − g. Since s and g are positive, the transformations preserve the location order and normalized regret. The same transforms apply to all 36 cells within a block.

| Family | Latent function F(z) and optimum |
|---|---|
| `cusp` | min(0.12 + 0.025 abs(z) + 0.28 sin²(0.8z), −1 + abs(z−c)/w). The nonsmooth true branch rises linearly from c and the background is positive. |
| `double_basin` | Set t = z−c, u = z−d, q = tu/(abs(d−c)w). F = −1 + 2q²/(1+q²) + 0.52t²/(t²+u²). Both penalties are smooth and nonnegative. They vanish together only at c. At d the value is −0.48. The curvature there is 4/w² − 1.04/(c−d)² > 0 over these parameter ranges, so d is a shallower local minimum. |
| `chirp` | With t = z−c, the middle smooth frequency k, and block chirp rate k′, F = −1 + 0.5 log(1 + (t/(4w))²) + 0.65 sin²(kt+k′t²)/(1+0.02t²). The strictly positive distance penalty for t ≠ 0 and the nonnegative modulation give a unique optimum at c. The sinusoidal phase has position-dependent derivative k + 2k′t. |
| `edge_well` | Let p = sign(c)(16−ew). F = min(0.08 + 0.003(z−d)² + 0.03 sin²(z), −1 + log²(1 + abs(z−p)/w)). Its optimum is p, either exactly on the boundary or inside by between 0.1w and 1.75w. The shallower background remains positive. |

All trigonometric arguments use radians. The generator's minimum is mathematical, and external coordinates and values use binary64. The evaluator explicitly maps each stored external endpoint to exactly −16 or 16. Mapping an interior minimizer to x and back can incur rounding, especially on the narrow cusp. The analytic fixtures accept up to 10⁻¹⁰ in normalized gap at that mapped point; scoring still uses the original 0.01 target. In a finite-precision run, several coordinates can return the same rounded minimum.

These are synthetic one-dimensional objectives. Width sets the shape of each family's latent well and has different geometric meanings across families. The declared transfer distribution includes both exact-boundary and near-boundary optima.
