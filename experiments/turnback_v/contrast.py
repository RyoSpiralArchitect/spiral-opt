"""A dimensionless depth comparison on the same paid prefix as response rule 30."""
from dataclasses import dataclass
from itertools import product
import math

from experiments.turnback_v import design


@dataclass(frozen=True)
class Guard:
    k: int
    j: int

    def accepts(self, value):
        return value is not None and abs(value - (1./6. + self.k/128.)) <= self.j/1024.


FIRST = len(design.WINDOWS)
BASE = 30
GUARDS = tuple(Guard(k,j) for k,j in product(range(-2,3), (1,2,4,6,8,12,16,24,32,48,64)))


def value(paid):
    points = dict(paid[:254])
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda k:points[xs[k]])
    others = xs[:max(0,i-1)] + xs[i+2:]
    if not others:
        return None
    other = min(points[x] for x in others)
    high = max(points.values())
    if not high > other:
        return None
    z = (other - points[xs[i]])/(high - other)
    return z if math.isfinite(z) else None


def accepts(rule, response, flags, depth):
    if rule < FIRST:
        return design.use(rule, response, flags)
    return design.use(BASE, response, flags) and GUARDS[rule-FIRST].accepts(depth)
