"""Independent panels registered before fitting the inner shape."""
from experiments.short_flank.design import CELLS, FAMILIES, ROLES as PREVIOUS_ROLES, objective, parameters

PANELS = {"confirm-a": (52428800, 202612061401), "confirm-b": (52428800, 202612061402)}
LEVELS = (("coarse",.01), ("strict",.001))
ROLES = (*PREVIOUS_ROLES, "whole_band", "exterior_window", "inner_shape")
