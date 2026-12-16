"""The earlier 54 slots in two larger panels. Only the last call may change."""
from experiments.turnback_v.design import CELLS, GROUP, REGIMES, objective
from experiments.turnback_v.design import PRIMARY as NOMINAL

PANELS = {"confirm-a": (18_874_368, 202612160201), "confirm-b": (18_874_368, 202612160202)}
DEPTH = (30, 31)
INDEPENDENT = (36, 37)
DEV = 2_097_152
BUDGET = 256
