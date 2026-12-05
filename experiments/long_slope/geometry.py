"""Signed long-side slope relative to the steeper inner secant."""
from dataclasses import dataclass
import math

EDGES = (0., *(2. ** (j / 8) for j in range(-320, 33)), math.inf)
DIRECTIONS = ("either", "rise", "fall")


@dataclass(frozen=True)
class Rule:
    direction: str
    low: int
    high: int

    def accepts(self, ratio, expanded=False):
        if ratio is None or self.direction == "parent":
            return False
        if self.direction == "rise" and ratio <= 0. or self.direction == "fall" and ratio >= 0.:
            return False
        low = max(0, self.low - int(expanded))
        high = min(len(EDGES) - 1, self.high + int(expanded))
        return EDGES[low] < abs(ratio) <= EDGES[high]


PARENT = Rule("parent", 0, 0)
ALL = Rule("either", 0, len(EDGES) - 1)


def observed(points, vertex, profile):
    """Return the signed ratio and the two paid points in outward order."""
    if profile is None or profile.status != 3:
        return None
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    toward = 1 if vertex > xs[i] else -1
    step = toward if profile.long_side == 0 else -toward
    near, far = xs[i + 2 * step], xs[i + 3 * step]
    y0, y1 = points[near], points[far]
    assert y0 != y1 and profile.long_slope > 0.
    ratio = profile.long_slope if y1 > y0 else -profile.long_slope
    return ratio, near, y0, far, y1
