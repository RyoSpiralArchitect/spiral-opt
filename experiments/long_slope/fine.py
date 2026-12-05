"""A signed positive-slope window in the octave seen on development data."""
from dataclasses import dataclass

CELLS = 4096
ORIGIN = 2. ** -48
STEP = 2. ** -60


def edge(k):
    return ORIGIN + k * STEP


@dataclass(frozen=True)
class FineRule:
    low: int
    high: int

    def accepts(self, ratio, expanded=False):
        if ratio is None or self.low == self.high:
            return False
        return edge(self.low-int(expanded)) < ratio <= edge(self.high+int(expanded))
