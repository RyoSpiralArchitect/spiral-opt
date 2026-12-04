"""Registered panels, widths, diagnostic objectives and case order."""
import math
from experiments.three_valleys import design as base

PANELS = {name: (n, 202612051001 + i) for i,(name,n) in enumerate((
    ("familiar-a", 5242880), ("familiar-b", 5242880), ("affine-a", 1048576),
    ("affine-b", 1048576), ("smooth-a", 1048576), ("smooth-b", 1048576)))}
SHAPES = {"shape-a": (16384, 202612051007), "shape-b": (16384, 202612051008)}
SHAPE_CELLS = tuple((family, width, 256) for family in ("linear_well", "quadratic_well")
                    for width in base.WIDTHS)


def shape_case(block, family, width):
    c, d, scale = block["center"], block["decoy_center"], block["decoy_scale"]
    if family not in ("linear_well", "quadratic_well"):
        raise ValueError(f"unknown shape {family}")

    def objective(x):
        u = (x-c)/width
        well = abs(u) if family == "linear_well" else u*u
        return min(1-math.exp(-x*x), ((x-d)/scale)**2-.4, well-1.)

    return objective, (-16.,16.), -1., 1.
