"""Ordered negative-response windows and two larger confirmation panels."""
from dataclasses import dataclass
from itertools import product

from experiments.measured_v.design import CELLS, GROUP, PRIMARY, REGIMES, objective

PANELS = {"confirm-a": (16_777_216, 202612160101), "confirm-b": (16_777_216, 202612160102)}
TARGET = -1. / 6.
# Independent left and right reaches, in integer multiples of 1/8192.
REACH = (0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64, 96, 128, 256, 512)
SHAPES = ("any", "equal_caps", "equal_caps_and_long_flat", "equal_caps_and_bilateral_flat")


@dataclass(frozen=True)
class Window:
    left: int
    right: int
    shape: int

    def accepts(self, response, flags):
        return bool(flags & (1 << self.shape)) and TARGET-self.left/8192 <= response <= TARGET+self.right/8192


# Rule 0 is the incumbent. Rule 1 repeats the earlier unbounded negative-response control.
WINDOWS = (None, None, *(Window(l, r, s) for l, r, s in product(REACH, REACH, range(len(SHAPES))) if l or r))


def use(rule, response, flags):
    if not rule or not flags:
        return False
    return rule == 1 or WINDOWS[rule].accepts(response, flags)
