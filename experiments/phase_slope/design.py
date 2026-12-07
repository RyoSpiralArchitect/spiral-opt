"""Frozen phase comparison on synthetic bounded one-dimensional objectives."""
from experiments.bilateral_finish.design import CELLS, FAMILIES, objective

PHASE_TICKS = (0, -1, 1, 2)
PANELS = {"confirm-a": (32_768_000, 202612071701), "confirm-b": (32_768_000, 202612071702)}
RAW_LOW = float.fromhex("0x1.de2b851eb84f5p-48")
RAW_HIGH = float.fromhex("0x1.de2b851eb84fcp-48")
BUDGET = 256

def accepts_raw(ratio):
    return ratio is not None and RAW_LOW <= ratio <= RAW_HIGH
