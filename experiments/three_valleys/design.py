"""Frozen panel sizes, controls and the smooth three-well diagnostic."""
import math
from itertools import product

from experiments.refinement_sweep.cases import make_case as historical_case

FAMILIES = {
    "familiar": ("flat_needle", "hidden", "asymmetric", "ripple_decoy"),
    "affine": ("cusp", "double_basin", "chirp", "edge_well"),
    "smooth": ("smooth_three",),
}
PANELS = {
    "familiar-a": (655360, 202612050701),
    "familiar-b": (655360, 202612050702),
    "affine-a": (131072, 202612050703),
    "affine-b": (131072, 202612050704),
    "smooth-a": (131072, 202612050705),
    "smooth-b": (131072, 202612050706),
}
WIDTHS = (0.015, 0.06)
BUDGETS = (256, 512)


def cells(domain):
    return tuple(product(FAMILIES[domain], WIDTHS, BUDGETS))


def bump(u, skew=0.0):
    if abs(u) >= 1:
        return 0.0
    square = u*u
    return math.exp(-square * (1 + skew*u) / (1 - square))


def make_case(block, family, width):
    if family != "smooth_three":
        return historical_case(block, family, width)
    c, d = block["center"], block["decoy_center"]
    w = 3*width
    s = 0.5*block["narrow_side"]
    wd = 0.45*block["decoy_scale"]

    def objective(x):
        return (1 - 2*bump((x-c)/w, s) - 1.35*bump((x-d)/wd)
                - 0.8*bump(x/0.35))

    return objective, (-16.0, 16.0), -1.0, 1.0
