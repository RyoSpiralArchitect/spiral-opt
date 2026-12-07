"""Observation-only gates for the parent's distinct, vetoed final V offer."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

from experiments.valley_scale.design import RADII

FIELDS = ("steep", "balance", "span", "fit", "basin", "midpoint")
KINDS = ("slope", "shape", "basin", "midpoint", "union", "intersection")
MISSING_BASIN = -9.


def features(points, vertex):
    xs = sorted(points)
    ys = [points[x] for x in xs]
    i = min(range(len(xs)), key=ys.__getitem__)
    b, y = xs[i], ys[i]
    ml = (ys[i-1]-y)/(b-xs[i-1])
    mr = (ys[i+1]-y)/(xs[i+1]-b)
    steep = max(ml, mr)
    apex = y - steep * abs(vertex-b)
    high = max(ys)
    relief = high - apex
    caps = [max(ys[i+2*j], ys[i+3*j]) for j in (-1, 1)]
    half_width = (min(caps)-apex) / steep
    if half_width <= 0. or relief <= 0.:
        raise ValueError("a valid shoulder and a strict inner minimum are required")
    span = (xs[i+1]-xs[i-1])/half_width
    fit = 0.
    for sign, cap in zip((-1,1), caps):
        for step in (2,3):
            j = i + sign*step
            predicted = min(cap, apex + steep * abs(xs[j]-vertex))
            fit = max(fit, abs(ys[j]-predicted)/relief)
    floors = []
    for j in range(1, len(xs)-1):
        if abs(j-i) < 4 or not ys[j] < min(ys[j-1],ys[j+1]):
            continue
        dl, dr = xs[j]-xs[j-1], xs[j+1]-xs[j]
        a = (ys[j-1]-ys[j])/dl
        c = (ys[j+1]-ys[j])/dr
        curvature = (a+c)/(dl+dr)
        gradient = c - curvature*dr
        offset = -.5*gradient/curvature
        floor = ys[j] + .5*gradient*offset if -dl < offset < dr else ys[j]
        floors.append(floor)
    ratio, midpoint = MISSING_BASIN, 2.
    if floors and min(floors) < high:
        alt = min(floors)
        ratio = (apex-alt)/(high-alt)
        midpoint = min(abs((high-f)-(f-apex))/relief for f in floors)
    return (steep, min(ml,mr)/steep, span, fit, ratio, midpoint), apex


@dataclass(frozen=True)
class Rule:
    kind: str
    limits: tuple = ()

    def accepts(self, f, calibration):
        steep, balance, span, fit, basin, mid = f
        if self.kind == "parent":
            return False
        if self.kind == "slope":
            return abs(steep/calibration["slope"]-1.) <= self.limits[0]
        if self.kind == "shape":
            b, w, e = self.limits
            return (balance >= b) & (span <= w) & (fit <= e)
        near = (basin != MISSING_BASIN) & (abs(basin-calibration["basin"]) <= self.limits[0])
        if self.kind == "basin":
            return near
        central = mid <= self.limits[-1]
        if self.kind == "midpoint":
            return central
        if self.kind == "union":
            return near | central
        if self.kind == "intersection":
            return near & central
        raise ValueError(self.kind)


def candidates():
    yield Rule("parent")
    for x in (2.**-46, 2.**-36, 2.**-26, .01):
        yield Rule("slope", (x,))
    for row in product((0., .125, .25, .5), (.5, 1., 2., 4., 8.), (2.**-36, 2.**-24, 2.**-12, 1./64)):
        yield Rule("shape", row)
    for kind in ("basin","midpoint"):
        for e in RADII:
            yield Rule(kind, (e,))
    for kind in ("union","intersection"):
        for row in product(RADII, repeat=2):
            yield Rule(kind, row)


@lru_cache(maxsize=1)
def selection():
    return json.loads(Path(__file__).with_name("results").joinpath("selection.json").read_text())


def locked(name):
    selected = selection()
    index = selected["primary"] if name == "selected" else selected["champions"][name]
    return tuple(candidates())[index], selected["calibration"]
