"""Two new independent center streams, with off-width stress tests on paired subsets."""
from experiments.offset_v.design import OFF_GRID
from experiments.offset_v.layout import CELLS, GROUP, BUDGET, REGIMES, objective
from experiments.offset_v import layout as previous

PANELS = {"confirm-a": (20_971_520, 202612170101), "confirm-b": (20_971_520, 202612170102)}
STRESS = 1_048_576
FRESH = ("stress-a","stress-b",*PANELS)


def cells(panel):
    return OFF_GRID if panel.startswith("stress") else CELLS


def size(panel,history=False):
    if panel.startswith("stress"):
        return 524_288 if history else STRESS
    return (previous.PANELS if history else PANELS)[panel][0]


def param(panel):
    return "confirm-"+panel[-1]+".params"
