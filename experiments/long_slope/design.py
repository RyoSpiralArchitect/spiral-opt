"""Paired panel registration and sparse census record format."""
import struct
from experiments.bilateral_finish.design import CELLS, FAMILIES, objective
from experiments.inner_band import lock as previous

PANELS = {"confirm-a": (65536000, 202612061501), "confirm-b": (65536000, 202612061502)}
# Zero-based center, cell, old case byte, long side in x (-1 left, +1 right), reserved,
# signed normalized secant, long and short initial spans in their own fitted half-widths.
ROW = struct.Struct("<IBBbB3d")
LEVELS = {"strict": .001, "coarse": .01}
