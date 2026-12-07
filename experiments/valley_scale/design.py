"""Prespecified cases and thresholds for last-point transfer at 256 calls."""
from itertools import product
import math

from experiments.bilateral_finish.design import FAMILIES
from experiments.phase_slope.design import BUDGET

TICKS = (0, -2, 2, 4, -3, 1, 3)
NEW_TICKS = (-3, 1, 3)
WIDTHS = (.015, .06, .0125, .0225)
CELLS = tuple((*case, .4) for case in product((2, *NEW_TICKS), range(3), WIDTHS)) + tuple(
    (1, family, width, .25) for family, width in product(range(3), WIDTHS[2:]))
PANELS = {"confirm-a": (8_388_608, 202612072101), "confirm-b": (8_388_608, 202612072102)}
RADII = tuple(2. ** -i for i in (46, 36, 26, 18, 12, 8, 4))

def panel_cells(panel):
    return CELLS[-6:] if panel.startswith("challenge-") else CELLS


def objective(p, family, width, depth, changed_background=False):
    c, _, d, scale, weight, frequency = p[:6]
    def fun(x):
        u = (x - c) / width
        if family == 0:
            well = abs(u) - 1.
        elif family == 1:
            well = u * u - 1.
        else:
            well = u * u - 1. + weight * math.sin(frequency * u) ** 2
        background = 1. - math.exp(-x*x)
        if changed_background and abs(x) < 1.:
            z = x*x
            h = 1.-z
            background += .05*z*z*h*h*h
        return min(background, ((x-d) / scale) ** 2 - depth, well)
    return fun
