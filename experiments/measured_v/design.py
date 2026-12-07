"""Frozen panels, pre-probe shape checks, response windows and terminal positions."""
from itertools import product

from experiments.background_crossing.design import CELLS, GROUP, PRIMARY, REGIMES, WIDTHS, objective

PANELS = {"confirm-a": (14_680_064, 202612080301), "confirm-b": (14_680_064, 202612080302)}
DEVELOPMENT_CENTERS = 1_048_576
STENCILS = ("any", "one_flat", "both_flat", "equal_flat", "line_loose", "line_tight",
            "line_and_opposite_flat", "line_or_equal_flat")
DISTANCES = ("any", "outside_bracket", "outside_grid_spacing_and_bracket")
BALANCES = (1., .25, .0625)
WINDOWS = (.0625, .5, 1., 2.)
ACTIONS = ("return", "half", "full")
# Even when no response window accepts the probe, a reserved branch pays for the displaced point.
RULES = [None]
for stencil, distance, balance in product(range(8), range(3), range(3)):
    RULES.append((stencil, distance, balance, 0, 0))
    RULES.extend((stencil, distance, balance, window, action)
                 for window, action in product(range(4), (1, 2)))


def control(rule):
    if not rule:
        return 0
    s, d, b, _, _ = RULES[rule]
    return RULES.index((s, d, b, 0, 0))


def active(rule, mask, distance, balance):
    return bool(mask & (1 << rule[0])) and distance >= rule[1] and balance >= rule[2]
