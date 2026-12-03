"""Allocate 48 calls using observed valley relief and the geometry of uncovered gaps."""
from bisect import bisect_left
from functools import lru_cache
import hashlib
import heapq
from itertools import product
import math

from spiral_refine import _minima
from .solver import _grid, _Samples, _Valley, _PAIR, _HEADER


RULES = {f"r-{gap}-{threshold}-{stop}": (gap, threshold, stop)
         for gap, threshold, stop in product(("spread", "contrast"),
                                              ("any", "relative", "steep"), ("off", "w16", "w64"))}
_LABELS = ("grid", "spread", "contrast", "parabolic", "anchor_guard", "anchor_interleave")
_TAG = {label: bytes([i]) for i, label in enumerate(_LABELS)}
_STOP = {"off": 0, "w16": 16, "w64": 64}


def _trace_start(rule_id, bounds, budget):
    return hashlib.sha256(b"spiral-opt/allocation-relief/v1\0" + rule_id.encode("ascii") +
                          b"\0" + _HEADER.pack(*bounds, budget))


def trace_digest(rule_id, bounds, budget, events):
    """Hash the ordered start settings and typed (context, x, f) events."""
    h = _trace_start(rule_id, bounds, budget)
    for label, a, c, x, y in events:
        h.update(_TAG[label] + _PAIR.pack(a, c) + _PAIR.pack(x, y))
    return h.hexdigest()


@lru_cache(maxsize=16)
def _spread_grid(lo, hi, n):
    probes, xs, _, old_gaps = _grid(lo, hi, n)
    m = len(xs)-1
    target = m*(math.sqrt(5)-1)*0.5
    if m == 1:
        stride = 1
    else:
        stride = min((i for i in range(1, m) if math.gcd(i, m) == 1),
                     key=lambda i: (abs(i-target), i))
    ranks = [0]*m
    for j in range(m):
        ranks[(m//2 + j*stride) % m] = j
    left_rank = dict(zip(xs, ranks))
    gaps = tuple((w, left_rank[a], a, c) for w, _, a, c in old_gaps)
    return probes, xs, tuple(ranks), gaps


def _eligible(mode, a, b, c, values, lowest, highest, span):
    """Scale-free local shoulder relief; halve values if the total span overflows."""
    shoulder, bottom = max(values[a], values[c]), values[b]
    if shoulder <= bottom:
        return False
    if mode == "any":
        return True
    delta = highest-lowest
    if math.isfinite(delta):
        relief = (shoulder-bottom)/delta
    else:
        relief = (shoulder*0.5-bottom*0.5)/(highest*0.5-lowest*0.5)
    if mode == "relative":
        return relief >= 1/16
    return relief >= 8*(max(b-a, c-b)/span)


class _SpreadSamples(_Samples):
    def _deficit(self, i, scale):
        if i == 0 or i+1 == len(self.xs):
            return 0.0
        p, x, q = self.xs[i-1:i+2]
        yp, y, yq = (self.values[p]*scale, self.values[x]*scale, self.values[q]*scale)
        t = (x-p)/(q-p)
        return (yp-y)*(1-t) + (yq-y)*t

    def choose_gap(self, contrast, scale):
        """Contrast examines the first eight still-live gaps in the widest class."""
        if not contrast:
            return self.explore()
        choices = []
        while self.heap and len(choices) < 8:
            if choices and self.heap[0][0] != choices[0][1][0]:
                break
            entry = heapq.heappop(self.heap)
            a, c = entry[-2:]
            i = bisect_left(self.xs, c)
            if self.xs[i-1] == a:
                score = max(0.0, self._deficit(i-1, scale), self._deficit(i, scale))
                choices.append((score, entry))
        if not choices:
            return None
        chosen = max(range(len(choices)), key=lambda j: choices[j][0])
        for j, (_, entry) in enumerate(choices):
            if j != chosen:
                heapq.heappush(self.heap, entry)
        a, c = choices[chosen][1][-2:]
        return a, c, a+(c-a)*0.5


def run_rule(rule_id, fun, bounds, budget, capture=False):
    """Spend a fixed grid prefix, then give each next call to a valley or a wide gap.

    Valley admissions compare relief to the observed range and domain width.
    Admitted valleys retain their eligibility while polished, until 12 probes,
    lack of a representable probe, or the optional bracket-width cutoff.
    At most three consecutive polish calls precede a mandatory exploration.
    """
    if rule_id not in RULES:
        raise ValueError(f"unknown relief rule {rule_id!r}")
    if type(budget) is not int or not 50 <= budget < 2**64:
        raise ValueError("budget must leave two scout calls and fit uint64")
    lo, hi = map(float, bounds)
    span = hi-lo
    if not lo < hi or not math.isfinite(span):
        raise ValueError("finite ordered bounds with finite span required")
    gap_mode, threshold, stop = RULES[rule_id]
    n = budget-48
    probes, xs, ranks, gaps = _spread_grid(lo, hi, n)
    trace = _trace_start(rule_id, (lo, hi), budget)
    evaluated = hashlib.sha256()
    events = [] if capture else None
    best_x, best, highest = None, math.inf, -math.inf
    calls = 0
    grid_prefix = _TAG["grid"] + _PAIR.pack(lo, hi)

    def pay(label, a, c, x):
        nonlocal best_x, best, highest, calls
        if calls >= budget or not lo <= x <= hi:
            raise RuntimeError("out-of-bounds or over-budget allocation")
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("objective must return finite scalars")
        calls += 1
        if y < best:
            best_x, best = x, y
        if y > highest:
            highest = y
        xy = _PAIR.pack(x, y)
        evaluated.update(xy)
        trace.update((grid_prefix if label == "grid" else _TAG[label]+_PAIR.pack(a,c)) + xy)
        if events is not None:
            events.append((label, a, c, x, y))
        return y

    values = {x: pay("grid", lo, hi, x) for x in probes}
    samples = _SpreadSamples(xs, values, ranks, gaps, "wide", n)
    scout_best = best
    valleys = []
    if highest > best:
        for i in _minima([values[x] for x in xs]):
            a, b, c = xs[max(0,i-1)], xs[i], xs[min(len(xs)-1,i+1)]
            if _eligible(threshold, a, b, c, values, best, highest, span):
                valleys.append(_Valley(b))
                if len(valleys) == 4:
                    break

    explored = polished = parabolic = streak = 0
    stop_width = (span/(n-1))/_STOP[stop] if _STOP[stop] else 0.0
    for _ in range(48):
        proposal = None
        while valleys and streak < 3:
            valley = min(valleys, key=lambda v: (values[v.b], v.b))
            proposal = samples.polish(valley)
            if proposal is not None and proposal[2]-proposal[1] > stop_width:
                break
            valleys.remove(valley)
            proposal = None

        if proposal is None:
            contrast = gap_mode == "contrast" and explored % 2 == 1
            gap = samples.choose_gap(contrast, 1.0 if math.isfinite(highest-best) else 0.5)
            if gap is None:
                break
            a, c, x = gap
            y = pay("contrast" if contrast else "spread", a, c, x)
            samples.add(x, y)
            explored += 1
            streak = 0
            if y < min(values[a], values[c]):
                valleys[:] = [v for v in valleys if v.b != a and v.b != c]
                if _eligible(threshold, a, x, c, values, best, highest, span):
                    valleys.append(_Valley(x))
                    valleys.sort(key=lambda v: (values[v.b], v.b))
                    del valleys[4:]
        else:
            label, a, c, x = proposal
            y = pay(label, a, c, x)
            samples.add(x, y)
            polished += 1
            streak += 1
            valley.parabolic = label == "parabolic"
            parabolic += valley.parabolic
            valley.count += 1
            if y < values[valley.b]:
                valley.b = x
            if valley.count == 12:
                valleys.remove(valley)

    result = dict(x=best_x, fun=best, physical=calls, logical=calls, cache_hits=0,
                  scout_calls=n, scout_best=scout_best, explore_calls=explored,
                  polish_calls=polished, parabolic_calls=parabolic, anchor_calls=polished-parabolic,
                  evaluations_sha256=evaluated.hexdigest(), trace_sha256=trace.hexdigest())
    if capture:
        result["trace"] = events
    return result
