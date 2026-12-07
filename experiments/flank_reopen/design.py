"""Fixed flank routes, candidate ordering and independent panels."""
from dataclasses import dataclass
from itertools import product

from experiments.valley_scale import design as previous

STATUSES = (0, 1, 2, 4)
STATUS_NAMES = ("missing", "equal_extents", "long_below_four", "long_not_flat", "flat_long_short_rejected")
KINDS = ("inner", "basin", "one", "both", "union", "intersection")
TOLERANCES = tuple(2. ** -p for p in (46, 36, 26))
CELLS = tuple((*c, False) for c in previous.CELLS) + tuple((*c, True) for c in previous.CELLS[-6:])
PANELS = {"confirm-a": (10_485_760, 202612080101), "confirm-b": (10_485_760, 202612080102)}
GROUP = 256


@dataclass(frozen=True)
class Rule:
    kind: str
    statuses: tuple
    tolerance: int
    bit: int

    def choose(self, status, bits):
        return status in self.statuses and bool(bits & (1 << self.bit))


def tests():
    yield "open", -1, 0
    for j, kind in enumerate(KINDS):
        for k in range(len(TOLERANCES)):
            yield kind, k, 1 + 3*j + k


def candidates():
    yield Rule("parent", (), -1, 0)
    for kind, tolerance, bit in tests():
        for mask in range(1, 1 << len(STATUSES)):
            selected = tuple(status for j, status in enumerate(STATUSES) if mask & (1 << j))
            yield Rule(kind, selected, tolerance, bit)


RULES = tuple(candidates())
PRIMARY = tuple(j for j,(p,f,w,d,alt) in enumerate(CELLS)
                if p in previous.NEW_TICKS and f==0 and w in previous.WIDTHS[2:] and d==.4 and not alt)
