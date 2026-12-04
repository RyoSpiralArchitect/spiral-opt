"""One observed three-valley exception to the locked height gate."""
from dataclasses import dataclass
from types import FunctionType

from experiments import flank_height
from experiments.flank_height import solver as height

LOCKED_RULE = "height-or-three-separated-valleys"
HEIGHT_RULE = height.parse(flank_height.LOCKED_RULE)


def count_valleys(points, bounds, budget):
    """Count separated descents and recoveries in x order using B−1 paid points."""
    ordered = sorted(points)
    low, high = min(points.values()), max(points.values())
    scale = 0.5 if high - low == float("inf") else 1.0
    excursion = (high * scale - low * scale) / 16
    if excursion == 0:
        return 0
    spacing = (bounds[1] - bounds[0]) / (budget - 49)
    peak = points[ordered[0]] * scale
    trough = previous = None
    count = 0
    for x in ordered[1:]:
        y = points[x] * scale
        if trough is None:
            peak = max(peak, y)
            if peak - y >= excursion:
                trough = (x, y)
        elif y < trough[1]:
            trough = (x, y)
        elif y - trough[1] >= excursion:
            if previous is None or trough[0] - previous >= 4 * spacing:
                count += 1
                previous = trough[0]
            peak = y
            trough = None
    return count


@dataclass(frozen=True)
class Evidence(height.Evidence):
    valleys: int


def valley(points, bounds, budget):
    shape = height.valley(points, bounds, budget)
    if shape is None:
        return None
    return Evidence(**vars(shape), valleys=count_valleys(points, bounds, budget))


def choose(rule, shape, offers, native):
    if shape is not None and (height.prior.accepts(HEIGHT_RULE, shape) or shape.valleys >= 3):
        return offers[height.finish.ACTIONS.index(("symmetric", 1.))]
    return native


_entry = height.finish.run_rule
_kernel = FunctionType(_entry.__code__, dict(_entry.__globals__, valley=valley, choose=choose,
                                             RULES={LOCKED_RULE: True}), _entry.__name__, _entry.__defaults__)


def run_locked(fun, bounds, budget, capture=False):
    """Spend the last physical call on precisely one of the two existing proposals."""
    return _kernel(LOCKED_RULE, fun, bounds, budget, capture=capture)
