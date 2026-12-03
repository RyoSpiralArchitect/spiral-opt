"""Limited parabolic interpolation on the frozen four-bracket refinement geometry."""
import math

from spiral_refine import _GOLDEN_SHORT, _minima, _vertex


SCHEDULES = {"anchor": (0, "free"), "p1-free": (1, "free")}
SCHEDULES.update({f"p{cap}-{policy}": (cap, policy)
                  for cap in (2, 4, 8, 12) for policy in ("free", "interleave", "stopfail")})


def _refine(evaluate, a, b, c, fa, fb, fc, known, limit, policy):
    used = improved = 0
    previous_parabolic = stopped = False
    for _ in range(12):
        x = None
        if used < limit and not stopped and not (policy == "interleave" and previous_parabolic):
            x = _vertex(a, b, c, fa, fb, fc, known)
        parabolic = x is not None
        if not parabolic:
            left_first = b - a >= c - b
            for left_side in (left_first, not left_first):
                endpoint = a if left_side else c
                x = b + (endpoint - b) * _GOLDEN_SHORT
                if min(b, endpoint) < x < max(b, endpoint) and x not in known:
                    break
            else:
                break
        fx = evaluate(x)
        known.add(x)
        previous_parabolic = parabolic
        if parabolic:
            used += 1
            improved += (fx < fb)
            if policy == "stopfail" and fx >= fb:
                stopped = True
        if fx < fb:
            if x < b:
                c, fc = b, fb
            else:
                a, fa = b, fb
            b, fb = x, fx
        elif x < b:
            a, fa = x, fx
        else:
            c, fc = x, fx
    return used, improved


def run_schedule(name, fun, bounds, budget):
    """Run a deterministic candidate with k4/r12/end/infill/equal geometry.

    The B-48 endpoint-inclusive grid, optional midpoint infill, ranking, cap and
    strict-best rules match spiral_refine. For each bracket a paid, safeguarded
    three-point parabolic probe consumes one interpolation slot. Free attempts
    until the limit. Interleave requires one anchor evaluation after each paid
    parabolic probe. Stopfail uses anchor for the rest of the bracket after the
    first paid interpolation that fails to improve the current b strictly.
    Failed guards cost no interpolation slot. Every bracket starts fresh.

    Additional integer fields parabolic_calls and parabolic_improvements count
    paid parabolic probes and their strict improvements over the current local
    incumbent b. anchor_calls counts all remaining paid local probes. All
    physical calls are charged, and x/fun retain the first best observed value.
    """
    if name not in SCHEDULES:
        raise ValueError(f"unknown interpolation schedule {name!r}")
    if type(budget) is not int or budget < 50:
        raise ValueError("budget must leave at least two grid evaluations after reserving 48")
    lo, hi = map(float, bounds)
    width = hi - lo
    if not math.isfinite(width) or not lo < hi:
        raise ValueError("finite ordered bounds with finite width required")
    limit, policy = SCHEDULES[name]
    physical = 0
    best_x, best = None, math.inf

    def evaluate(x):
        nonlocal physical, best_x, best
        if not lo <= x <= hi or physical >= budget:
            raise RuntimeError("out-of-bounds or over-budget objective request")
        physical += 1
        value = float(fun(x))
        if not math.isfinite(value):
            raise ValueError("objective must return a finite scalar")
        if value < best:
            best_x, best = x, value
        return value

    n = budget - 48
    points = [hi if i == n-1 else min(hi, lo + width*(i/(n-1))) for i in range(n)]
    values = [evaluate(x) for x in points]
    scout_best = best
    selected = _minima(values)[:4]
    initial = len(selected)
    known = set(points)
    slots = (4-initial)*12
    additions = []
    for j in range(slots):
        i = (2*j+1)*(n-1) // (2*slots)
        a, c = points[i], points[i+1]
        x = a + (c-a)*0.5
        if a < x < c and x not in known:
            additions.append((x, evaluate(x)))
            known.add(x)
    if additions:
        combined = sorted([*zip(points, values), *additions], key=lambda p: p[0])
        points, values = zip(*combined)
        selected = _minima(values)[:initial]

    refined = parabolic_calls = improvements = 0
    for i in selected:
        l, r = max(0, i-1), min(i+1, len(points)-1)
        before = physical
        paid, better = _refine(evaluate, points[l], points[i], points[r],
                               values[l], values[i], values[r], known, limit, policy)
        refined += (physical > before)
        parabolic_calls += paid
        improvements += better
    local = physical - n - len(additions)
    return dict(x=best_x, fun=best, physical=physical, logical=physical, cache_hits=0,
                scout_calls=n, scout_best=scout_best, infill_calls=len(additions),
                refinement_calls=local, initial_brackets=initial, refined_brackets=refined,
                parabolic_calls=parabolic_calls, parabolic_improvements=improvements,
                anchor_calls=local-parabolic_calls)
