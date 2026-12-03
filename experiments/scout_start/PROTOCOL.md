# Does the best scout point help Spiral Opt start closer to the hidden well?

The previous 16-center experiment found that a grid often discovered distant narrow wells and the optimizer sometimes refined them more accurately. This prospective follow-up compares four methods on 32 freshly drawn centers. It tests the benefit of passing the best scout point to a fresh optimizer call and retains the best observation across both stages.

## Cases and arms

Use the original hidden-well objective on [−16, 16], with exact minimum −1 at c. Draw 32 signed centers with Python random.Random(2026120402), drawing uniform(6,12) then choice((-1,1)) for each center. The previous panel used a different seed. Use widths 0.03 and 0.12 and optimizer seeds 0, 1 and 2, paired across arms and widths. Every run has 512 logical requests.

| Arm | Method |
|---|---|
| C512 | Fresh compact solver with 512 requests, starting at zero. |
| G512 | Equally spaced endpoint-inclusive grid with 512 points, computed once per center/width. |
| scout_start | Search a 256-point endpoint-inclusive grid, then run a fresh compact solver with 256 requests starting at the best grid point. |
| scout_reset | Run the same 256-point grid, then run a fresh compact solver with 256 requests starting at zero. |

The grid visits points in ascending order and retains the first minimum. Both split arms return the best over the full run, with first-stage precedence on ties. Execute and charge every G256 scout for each split arm/seed to measure that run's physical cost. Fresh stage-two caches start empty. Repeated evaluations across stages are paid again; the repeated scout point in the seeded start is charged. For each compact call use the original public API/settings: contract_secant, tail value reuse, deterministic completed-session reuse, the same constant revision label and other v0.18 defaults. There is no reinvestment of saved requests. Record all stage costs and verify them against external call counts.

## Outcomes and primary decision

A stage or complete run discovers the well if it observes a value below zero. Near-optimal means its lowest observed value plus one is at most 0.01. Preserve the first- and second-stage outcomes separately, as well as whole-run outcomes, locations, gaps, externally counted physical calls, logical requests and cache hits. Verification of the objective formula at a returned location is outside the method's budget.

For each width and arm, give each center equal weight. Average the near-optimal indicator over the three seeds within a center before averaging over the 32 centers. G512 contributes one outcome per center. At primary width 0.03, the predeclared descriptive criterion requires scout_start to exceed **both** C512 and scout_reset by at least 10 percentage points in this center-averaged near-optimal rate. Each difference is the mean of paired within-center differences. Also report centers with positive, tied and negative differences against each control, and centers with gains against both. Width 0.12 is secondary. Identical seed counts make pooled run proportions numerically equal to the center-weighted rates; the randomization unit is the center.

The fixed panel has 64 center/width cases and 640 arm runs. The geometry and these logical budgets define the scope of the comparison.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -I experiments/scout_start/run.py --output /tmp/scout-start.json
