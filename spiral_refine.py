"""Deterministic grid, infill and local-refinement candidates; standard library only."""

from itertools import product
import math


_GOLDEN_SHORT = (3.0 - math.sqrt(5.0)) / 2.0
_LOCALS = ("gold", "anchor", "parabolic", "hybrid")
CANDIDATES = {}
for _k, _r, _layout, _spare, _local, _allocation in product(
    (1, 2, 4), (6, 12, 18), ("end", "shift"), ("expire", "infill"), _LOCALS, ("equal", "ranked")
):
    if _k == 1 and (_spare == "infill" or _allocation == "ranked"):
        continue
    _id = f"k{_k}-r{_r}-{_layout}-{_spare}-{_local}-{_allocation}"
    CANDIDATES[_id] = dict(k=_k, r=_r, layout=_layout, spare=_spare, local=_local, allocation=_allocation)


def _minima(values):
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


def _allowances(m, r, allocation):
    if allocation == "equal" or m == 1:
        return [r] * m
    base = r // 2
    extra = m * (r - base)
    weights = range(m, 0, -1)
    denominator = sum(weights)
    caps = [base + extra*w // denominator for w in weights]
    order = sorted(range(m), key=lambda i: (-(extra * (m-i) % denominator), i))
    for i in order[:m*r - sum(caps)]:
        caps[i] += 1
    return caps


def _golden(evaluate, a, c, known, cap):
    width = c - a
    left = a + width * _GOLDEN_SHORT
    right = c - width * _GOLDEN_SHORT
    if not a < left < right < c or left in known or right in known:
        return
    f_left, f_right = evaluate(left), evaluate(right)
    known.update((left, right))
    for _ in range(cap - 2):
        if f_left <= f_right:
            c, right, f_right = right, left, f_left
            left = a + (c - a) * _GOLDEN_SHORT
            if not a < left < right or left in known:
                break
            f_left = evaluate(left)
            known.add(left)
        else:
            a, left, f_left = left, right, f_right
            right = c - (c - a) * _GOLDEN_SHORT
            if not left < right < c or right in known:
                break
            f_right = evaluate(right)
            known.add(right)


def _vertex(a, b, c, fa, fb, fc, known):
    """Return an interior minimum of the three-point quadratic, or None."""
    if not a < b < c or fb > min(fa, fc):
        return None
    width = c - a
    y_scale = max(abs(fa), abs(fb), abs(fc))
    if y_scale == 0:
        return None
    # Normalize both axes before forming products; finite endpoints can differ
    # by more than the largest float in objective space.
    l, r = (b - a)/width, (c - b)/width
    dl = fa/y_scale - fb/y_scale
    dr = fc/y_scale - fb/y_scale
    denominator = 2 * (r*dl + l*dr)
    if denominator <= 0:
        return None
    fraction = (r*r*dl - l*l*dr) / denominator
    if not -l < fraction < r:
        return None
    x = b + width * fraction
    guard = max(width / 64, 4 * math.ulp(b))
    if not a < x < c or min(x-a, abs(x-b), c-x) <= guard or x in known:
        return None
    return x


def _anchored(evaluate, a, b, c, fa, fb, fc, known, cap, parabolic):
    for _ in range(cap):
        x = _vertex(a, b, c, fa, fb, fc, known) if parabolic else None
        if x is None:
            left_first = b - a >= c - b
            for left_side in (left_first, not left_first):
                endpoint = a if left_side else c
                x = b + (endpoint - b) * _GOLDEN_SHORT
                if min(b, endpoint) < x < max(b, endpoint) and x not in known:
                    break
            else:
                return
        fx = evaluate(x)
        known.add(x)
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


def run_candidate(fun, bounds, budget, k, r, layout, spare, local, allocation):
    """Minimize a finite scalar callable using at most budget physical requests.

    Grid n=budget-k*r includes both endpoints. For interior index i=1..n-2
    the end layout uses i/(n-1); shift uses (i+0.5)/(n-1). A tied run with
    higher neighbors (where present) supplies its left-middle representative.
    Rank minima by value then sample index, and take M=min(k,number of minima).

    Infill allocates J=(k-M)*r midpoint slots to initial grid intervals
    floor((j+0.5)*(n-1)/J), j=0..J-1. Skip rounding collisions without
    replacement. Rank the combined ordered observations and select up to M.
    Equal assigns r probes per bracket. Ranked starts at floor(r/2) each and
    splits the remaining M*(r-floor(r/2)) slots by weights M..1, with largest
    remainders first and earlier rank breaking ties. Unused slots expire.

    Gold uses classical golden section. Anchor starts at the observed sample,
    probes the longer side first (left on ties), and retains its incumbent on
    ties. Parabolic tries the observed three-point quadratic vertex before
    each anchor step. It requires an interior minimum, a fresh coordinate
    separated from a,b,c by more than max(width/64,4*ulp(b)), and otherwise
    falls back to anchor. Hybrid chooses parabolic when the two initial
    shoulders have equal values strictly above their sampled minimum, otherwise
    gold. Each bracket spans its immediate sample neighbors, clamped at the
    endpoints. Returned x/fun describe the first best physical observation.
    """
    if type(k) is not int or k not in (1, 2, 4) or type(r) is not int or r not in (6, 12, 18):
        raise ValueError("unsupported bracket count or local budget")
    if type(budget) is not int or budget < k*r+2:
        raise ValueError("budget must fund the reservation and at least two grid calls")
    if layout not in ("end", "shift") or spare not in ("expire", "infill"):
        raise ValueError("unknown grid layout or spare-budget rule")
    if allocation not in ("equal", "ranked") or local not in _LOCALS:
        raise ValueError("unknown allocation or local rule")
    lo, hi = map(float, bounds)
    width = hi - lo
    if not math.isfinite(width) or not lo < hi:
        raise ValueError("finite ordered bounds with finite width required")

    physical = 0
    best_x, best = None, math.inf
    def evaluate(x):
        nonlocal physical, best_x, best
        if not lo <= x <= hi or physical >= budget:
            raise RuntimeError("out-of-bounds or over-budget request")
        physical += 1
        val = float(fun(x))
        if not math.isfinite(val):
            raise ValueError("objective must return a finite scalar")
        if val < best:
            best_x, best = x, val
        return val

    n = budget - k*r
    points, values = [], []
    for i in range(n):
        if i == n-1:
            x = hi
        else:
            pos = i + 0.5 if layout == "shift" and i > 0 else i
            x = min(hi, lo + width*(pos/(n-1)))
        points.append(x)
        values.append(evaluate(x))
    scout_best = best
    selected = _minima(values)[:k]
    initial = len(selected)
    known = set(points)
    slots = (k-initial) * r if spare == "infill" else 0
    additions = []
    for j in range(slots):
        i = (2*j + 1)*(n-1) // (2*slots)
        left, right = points[i], points[i+1]
        x = left + (right-left)*0.5
        if left < x < right and x not in known:
            additions.append((x, evaluate(x)))
            known.add(x)
    if additions:
        samples = sorted([*zip(points, values), *additions], key=lambda p: p[0])
        points, values = zip(*samples)
        selected = _minima(values)[:initial]

    refined = 0
    for i, cap in zip(selected, _allowances(len(selected), r, allocation)):
        left, right = max(i-1, 0), min(i+1, len(values)-1)
        a, b, c = points[left], points[i], points[right]
        fa, fb, fc = values[left], values[i], values[right]
        method = local
        if method == "hybrid":
            method = "parabolic" if fa == fc and fb < fa else "gold"
        before = physical
        if method == "gold":
            _golden(evaluate, a, c, known, cap)
        else:
            _anchored(evaluate, a, b, c, fa, fb, fc, known, cap, method == "parabolic")
        refined += (physical > before)
    return dict(x=best_x, fun=best, physical=physical, logical=physical, cache_hits=0,
                scout_calls=n, scout_best=scout_best, infill_calls=len(additions),
                refinement_calls=physical-n-len(additions), initial_brackets=initial,
                refined_brackets=refined)


def run_id(candidate_id, fun, bounds, budget):
    """Run one canonical entry of CANDIDATES, such as k4-r12-end-infill-gold-equal."""
    return run_candidate(fun, bounds, budget, **CANDIDATES[candidate_id])
