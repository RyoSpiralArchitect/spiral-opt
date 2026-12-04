"""Preregistered paired panels and an outcome-blind stream of confirm-distribution parameters."""
from itertools import product
from random import Random
from experiments.three_valleys import design as previous
from experiments.veto_finish.design import shape_case

PANELS = {"confirm-a": (10485760,202612051101), "confirm-b": (10485760,202612051102)}
FAMILIES = ("linear_well","quadratic_well","ripple_decoy")
CELLS = tuple(product(FAMILIES, previous.WIDTHS, (256,)))
GROUP_SIZE = 64
ROLES = ("native","v","curvature","veto","bilateral")


def objective(block, family, width):
    return (previous.make_case if family=="ripple_decoy" else shape_case)(block,family,width)


def parameters(seed):
    rng=Random(seed)
    while True:
        radius=rng.uniform(1.,14.)
        sign=rng.choice((-1,1))
        side=rng.choice((-1,1))
        decoy=-sign*rng.uniform(1.5,12.)
        scale=rng.uniform(.75,1.5)
        weight=rng.uniform(.12,.26)
        frequency=rng.uniform(4.,8.)
        rng.uniform(.35,.75)
        middle=rng.uniform(1.6,2.8)
        rng.uniform(5.,8.)
        yield (sign*radius,side,decoy,scale,weight,frequency,middle,0.,0.,0.,1.,0.,1.)
