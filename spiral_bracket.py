"""Deterministic grid and golden-section search for a bounded scalar objective."""

import math


_GOLDEN_SHORT = (3.0 - math.sqrt(5.0)) / 2.0
_MAX_BRACKETS = 4
_REFINEMENT_CAP = 12


def _rank_minima(values):
    """Collapse consecutive ties and rank local minima by (observed value, index)."""
    candidates = []
    first = 0
    while first < len(values):
        last = first
        while last + 1 < len(values) and values[last + 1] == values[first]:
            last += 1
        if (first == 0 or values[first - 1] > values[first]) and (
            last + 1 == len(values) or values[last + 1] > values[first]
        ):
            candidates.append((first + last) // 2)
        first = last + 1
    return sorted(candidates, key=lambda i: (values[i], i))


def _golden(evaluate, lo, hi, known):
    width = hi - lo
    left = lo + width * _GOLDEN_SHORT
    right = hi - width * _GOLDEN_SHORT
    if not lo < left < right < hi or left in known or right in known:
        return
    f_left, f_right = evaluate(left), evaluate(right)
    known.update((left, right))
    for _ in range(_REFINEMENT_CAP - 2):
        if f_left <= f_right:
            hi, right, f_right = right, left, f_left
            left = lo + (hi - lo) * _GOLDEN_SHORT
            if not lo < left < right or left in known:
                break
            f_left = evaluate(left)
            known.add(left)
        else:
            lo, left, f_left = left, right, f_right
            right = hi - (hi - lo) * _GOLDEN_SHORT
            if not left < right < hi or right in known:
                break
            f_right = evaluate(right)
            known.add(right)


def _anchored(evaluate, lo, best_x, hi, best_value, known):
    for _ in range(_REFINEMENT_CAP):
        longer_left = best_x - lo >= hi - best_x
        for left_side in (longer_left, not longer_left):
            endpoint = lo if left_side else hi
            x = best_x + (endpoint - best_x) * _GOLDEN_SHORT
            if min(endpoint, best_x) < x < max(endpoint, best_x) and x not in known:
                break
        else:
            return
        value = evaluate(x)
        known.add(x)
        if value < best_value:
            if left_side:
                hi = best_x
            else:
                lo = best_x
            best_x, best_value = x, value
        elif left_side:
            lo = x
        else:
            hi = x


def minimize_bracket_1d(fun, bounds, max_requests=512, *, recycle=False, anchored=False):
    """Return the first best evaluated point and a breakdown of actual calls.

    Supply a deterministic scalar callable returning finite values and two ordered
    finite bounds with finite width. Spend B-48 of the integer budget B >= 256
    on an endpoint-inclusive grid. Calls to repeated grid coordinates due to
    rounding still count. Each maximal flat run with higher neighbors (where
    present) supplies one local minimum at its left-middle index. Rank by value,
    then index. Let M be the smaller of four and the number of initial minima.

    With recycle=False, refine those M minima. With recycle=True, first assign
    J=12*(4-M) calls to midpoints of uniformly spaced initial grid intervals.
    For j=0..J-1 the interval index is floor((j+1/2)*(n-1)/J), for n grid points.
    An unrepresentable or previously seen midpoint consumes no call and its slot
    expires. Re-rank the sorted, combined observations and refine up to M minima.

    Each refinement spans the two neighbors of the selected point, clamped at
    the endpoints, with at most 12 new evaluations. With anchored=False use
    golden-section search: equal probe values retain the left side; a coordinate
    collision or loss of a strict interior terminates that bracket.

    With anchored=True retain the selected observation b as the local incumbent.
    Probe the longer side (left on a tie) at b + (endpoint-b)*(3-sqrt(5))/2,
    trying the other side if the probe would round onto a boundary or known
    sample. A strict improvement makes the old b the opposite endpoint and the
    new probe the incumbent. Otherwise move only the probed endpoint inward.
    If neither side admits a new probe, stop. Unused slots always expire.

    x and fun identify the best observed point, retaining the first evaluation
    on a tie. logical and physical count actual objective calls; cache_hits is
    zero. scout_calls and scout_best describe only the initial uniform grid.
    infill_calls and refinement_calls count paid calls in those phases.
    initial_brackets is M; refined_brackets counts brackets with a paid probe.
    Objective exceptions propagate to the caller.
    """
    if not callable(fun):
        raise TypeError("objective must be callable")
    if isinstance(max_requests, bool) or not isinstance(max_requests, int) or max_requests < 256:
        raise ValueError("max_requests must be an integer >=256")
    if not isinstance(recycle, bool):
        raise TypeError("recycle must be a bool")
    if not isinstance(anchored, bool):
        raise TypeError("anchored must be a bool")
    lo, hi = map(float, bounds)
    width = hi - lo
    if not math.isfinite(width) or not lo < hi:
        raise ValueError("finite ordered bounds with finite width required")

    physical = 0
    best_x, best_value = None, math.inf

    def evaluate(x):
        nonlocal physical, best_x, best_value
        if not lo <= x <= hi or physical >= max_requests:
            raise RuntimeError("out-of-bounds or over-budget objective request")
        physical += 1
        value = float(fun(x))
        if not math.isfinite(value):
            raise ValueError("objective must return a finite scalar")
        if value < best_value:
            best_x, best_value = x, value
        return value

    scout_calls = max_requests - _MAX_BRACKETS * _REFINEMENT_CAP
    points, values = [], []
    for i in range(scout_calls):
        x = hi if i == scout_calls - 1 else min(hi, lo + width * (i / (scout_calls - 1)))
        points.append(x)
        values.append(evaluate(x))
    scout_best = best_value
    candidates = _rank_minima(values)[:_MAX_BRACKETS]
    initial_brackets = len(candidates)
    known = set(points)

    if recycle and initial_brackets < _MAX_BRACKETS:
        slots = (_MAX_BRACKETS - initial_brackets) * _REFINEMENT_CAP
        additions = []
        for j in range(slots):
            i = ((2 * j + 1) * (scout_calls - 1)) // (2 * slots)
            left, right = points[i], points[i + 1]
            mid = left + (right - left) * 0.5
            if left < mid < right and mid not in known:
                additions.append((mid, evaluate(mid)))
                known.add(mid)
        if additions:
            samples = sorted([*zip(points, values), *additions], key=lambda p: p[0])
            points, values = zip(*samples)
            candidates = _rank_minima(values)[:initial_brackets]

    infill_calls = physical - scout_calls
    refined_brackets = 0
    for i in candidates:
        before = physical
        left = points[max(i - 1, 0)]
        right = points[min(i + 1, len(points) - 1)]
        if anchored:
            _anchored(evaluate, left, points[i], right, values[i], known)
        else:
            _golden(evaluate, left, right, known)
        if before < physical:
            refined_brackets += 1
    return dict(x=best_x, fun=best_value, logical=physical, physical=physical,
                scout_calls=scout_calls, scout_best=scout_best, cache_hits=0,
                infill_calls=infill_calls, refinement_calls=physical - scout_calls - infill_calls,
                initial_brackets=initial_brackets, refined_brackets=refined_brackets)
