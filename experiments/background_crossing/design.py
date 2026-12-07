"""Registered candidates, paired interventions and scoring populations."""
from dataclasses import dataclass
from itertools import product
import math
import struct

from experiments.flank_reopen import design as parent

WIDTHS = (.0125, .0225)
TICKS = (2, -3, 1, 3)
REGIMES = ("nominal", "amplitude", "depth", "independent", "ratio_preserved", "quartic")
CELLS = tuple((t, f, w, 0) for t, f, w in product(TICKS, range(3), WIDTHS)) + tuple(
    (1, f, w, v) for v, f, w in product(range(1, len(REGIMES)), range(3), WIDTHS))
PRIMARY = tuple(i for i, (t, f, _, v) in enumerate(CELLS) if t in (-3, 1, 3) and f == 0 and v == 0)
PANELS = {"confirm-a": (12_582_912, 202612080201), "confirm-b": (12_582_912, 202612080202)}
GROUP = 256
WINDOWS = tuple(2. ** -p for p in (12, 10, 8, 6, 4))
KINDS = ("cross", "midpoint", "old_v")
MASK = 2**64 - 1


@dataclass(frozen=True)
class Rule:
    side: int
    ladder: int
    window: int
    point: int


RULES = (None, *(Rule(*v) for v in product(range(2), range(3), range(5), range(3))))


def offset(bits, salt):
    x = (bits + salt) & MASK
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK
    x ^= x >> 31
    u = (x >> 11) * 2.**-53
    return -(.08 + .14*(2*u)) if u < .5 else .08 + .14*(2*u-1)


def shape(center, regime):
    bits = struct.unpack("<Q", struct.pack("<d", center))[0]
    amplitude = 1 + offset(bits, 0x9e3779b97f4a7c15) if regime in (1, 3, 4) else 1.
    depth = 1 + offset(bits, 0xd1b54a32d192ed03) if regime in (2, 3) else 1.
    if regime == 4:
        depth = 2*amplitude - 1
    return amplitude, depth


def objective(p, family, width, regime):
    center, _, competitor, scale, weight, frequency = p[:6]
    amplitude, depth = shape(center, regime)
    def evaluate(x):
        z = x*x
        background = 1. - amplitude*math.exp(-z-.04*z*z if regime == 5 else -z)
        u = (x-center)/width
        well = abs(u)-depth if family == 0 else u*u-depth
        if family == 2:
            well += weight*math.sin(frequency*u)**2
        return min(background, ((x-competitor)/scale)**2-.4, well)
    return evaluate
