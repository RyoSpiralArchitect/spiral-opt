"""Uniform scouting followed by 48 sequential observation-only allocation choices."""
from bisect import bisect_left
from functools import lru_cache
import hashlib
import heapq
from itertools import product
import math
import struct

from spiral_refine import _GOLDEN_SHORT, _minima, _vertex


RULES = {f"e{floor}-s{stale}-{gap}-{order}": (floor, stale, gap, order)
         for floor, stale, gap, order in product((0, 12, 24), (2, 4, 8),
                                                 ("wide", "low"), ("best", "round"))}
_LABELS = ("grid", "quota_wide", "quota_low", "idle_wide", "idle_low",
           "parabolic", "anchor_guard", "anchor_interleave")
_TAG = {name: bytes([i]) for i, name in enumerate(_LABELS)}
_PAIR = struct.Struct(">dd")
_HEADER = struct.Struct(">ddQ")
_SCALE = 1_000_000


def _trace_start(rule_id, bounds, budget):
    return hashlib.sha256(b"spiral-opt/allocation-sweep/v1\0" + rule_id.encode("ascii") +
                          b"\0" + _HEADER.pack(*bounds, budget))


def trace_digest(rule_id, bounds, budget, events):
    """Reconstruct the decision digest from a JSON-round-tripped event sequence."""
    digest = _trace_start(rule_id, bounds, budget)
    for label, a, c, x, y in events:
        digest.update(_TAG[label] + _PAIR.pack(a, c) + _PAIR.pack(x, y))
    return digest.hexdigest()


@lru_cache(maxsize=16)
def _grid(lo, hi, n):
    # Share only immutable, objective-independent geometry across calls.
    span = hi-lo
    probes = tuple(hi if i == n-1 else min(hi, lo + span*(i/(n-1))) for i in range(n))
    xs = tuple(dict.fromkeys(probes))
    bits = (n-2).bit_length()
    ranks = [int(f"{i:0{bits}b}"[::-1], 2) for i in range(len(xs)-1)]
    gaps = []
    for a, c, rank in zip(xs, xs[1:], ranks):
        if a < a + (c-a)*0.5 < c:
            width_bin = round(((c-a)/span) * (n-1) * _SCALE)
            gaps.append((-width_bin, rank, a, c))
    return probes, xs, tuple(ranks), tuple(gaps)


class _Valley:
    __slots__ = ("b", "count", "stale", "last", "parabolic")

    def __init__(self, b):
        self.b = b
        self.count = self.stale = 0
        self.last = -1
        self.parabolic = False


class _Samples:
    """Sorted paid coordinates and a lazily invalidated heap of unsampled gaps."""
    def __init__(self, xs, values, ranks, gaps, gap_rule, n):
        self.xs, self.values = list(xs), values
        self.grid, self.ranks = xs, ranks
        self.span, self.n = xs[-1] - xs[0], n
        self.low = gap_rule == "low"
        self.heap = [(w, min(values[a], values[c]) if self.low else 0.0, rank, a, c)
                     for w, rank, a, c in gaps]
        heapq.heapify(self.heap)

    def explore(self):
        while self.heap:
            _, _, _, a, c = heapq.heappop(self.heap)
            i = bisect_left(self.xs, c)
            if self.xs[i-1] == a:
                return a, c, a + (c-a)*0.5
        return None

    def add(self, x, y):
        i = bisect_left(self.xs, x)
        a, c = self.xs[i-1], self.xs[i]
        if not a < x < c:
            raise RuntimeError("new allocation point outside an open gap")
        self.xs.insert(i, x)
        self.values[x] = y
        grid_gap = bisect_left(self.grid, x)-1
        rank = self.ranks[grid_gap]
        for left, right in ((a, x), (x, c)):
            width = right-left
            if left < left + width*0.5 < right:
                size = round((width/self.span) * (self.n-1) * _SCALE)
                score = min(self.values[left], self.values[right]) if self.low else 0.0
                heapq.heappush(self.heap, (-size, score, rank, left, right))

    def polish(self, valley):
        b = valley.b
        i = bisect_left(self.xs, b)
        a, c = self.xs[max(0, i-1)], self.xs[min(len(self.xs)-1, i+1)]
        if not valley.parabolic:
            x = _vertex(a, b, c, self.values[a], self.values[b], self.values[c], self.values)
            if x is not None:
                return "parabolic", a, c, x
        longest_first = (a, c) if b-a >= c-b else (c, a)
        for end in longest_first:
            x = b + (end-b)*_GOLDEN_SHORT
            if min(b, end) < x < max(b, end) and x not in self.values:
                return ("anchor_interleave" if valley.parabolic else "anchor_guard"), a, c, x
        return None


def _admit(valleys, samples, a, c, x, y):
    if y >= min(samples.values[a], samples.values[c]):
        return
    # Fresh strict dips can displace an incumbent that was at a gap endpoint.
    valleys[:] = [v for v in valleys if v.b != a and v.b != c]
    valleys.append(_Valley(x))
    valleys.sort(key=lambda v: (samples.values[v.b], v.b))
    del valleys[4:]


def run_rule(rule_id, fun, bounds, budget, capture=False):
    """Minimize within a physical budget, using only paid (x, f(x)) observations.

    IDs encode the minimum exploration quota, tolerated consecutive local
    non-improvements, choice among widest gaps, and choice of active valley.
    Gaps are ranked by width rounded to millionths of the original nominal grid
    spacing. Ties use optional low endpoint value and then bit-reversed original
    interval index and left endpoint. The four best initial minima use the
    frozen plateau convention; an entirely level grid supplies no valley.
    A new strict dip at an explored midpoint can enter the four-valley pool.
    A valley retires after its stale limit, twelve paid polish steps or exhaustion.

    Trace events contain label, context endpoints, paid coordinate and paid value.
    Reproduce trace_sha256 with trace_digest(). evaluations_sha256 hashes the
    concatenated big-endian binary64 coordinate/value pairs in callback order.
    """
    if rule_id not in RULES:
        raise ValueError(f"unknown allocation rule {rule_id!r}")
    if type(budget) is not int or not 50 <= budget < 2**64:
        raise ValueError("budget must leave at least two grid evaluations and fit uint64")
    lo, hi = map(float, bounds)
    if not lo < hi or not math.isfinite(hi-lo):
        raise ValueError("finite ordered bounds with finite span required")
    floor, stale_limit, gap_rule, order = RULES[rule_id]
    n = budget-48
    probes, xs, ranks, gaps = _grid(lo, hi, n)
    trace = _trace_start(rule_id, (lo, hi), budget)
    evaluated = hashlib.sha256()
    events = [] if capture else None
    best_x, best = None, math.inf
    calls = 0
    grid_prefix = _TAG["grid"] + _PAIR.pack(lo, hi)

    def pay(label, a, c, x):
        nonlocal best_x, best, calls
        if not lo <= x <= hi or calls >= budget:
            raise RuntimeError("out-of-bounds or over-budget allocation")
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("objective must return finite scalars")
        calls += 1
        if y < best:
            best_x, best = x, y
        xy = _PAIR.pack(x, y)
        evaluated.update(xy)
        trace.update((grid_prefix if label == "grid" else _TAG[label] + _PAIR.pack(a, c)) + xy)
        if events is not None:
            events.append((label, a, c, x, y))
        return y

    values = {x: pay("grid", lo, hi, x) for x in probes}
    samples = _Samples(xs, values, ranks, gaps, gap_rule, n)
    scout_best = best
    valleys = []
    if max(values.values()) > scout_best:
        valleys = [_Valley(xs[i]) for i in _minima([values[x] for x in xs])[:4]]
    explored = polished = parabolic = 0
    for step in range(48):
        reserved = explored < (step+1)*floor//48
        proposal = None
        while valleys and not reserved:
            if order == "best":
                valley = min(valleys, key=lambda v: (values[v.b], v.b))
            else:
                valley = min(valleys, key=lambda v: (v.last, values[v.b], v.b))
            proposal = samples.polish(valley)
            if proposal is not None:
                break
            valleys.remove(valley)
        if proposal is None:
            gap = samples.explore()
            if gap is None:
                break
            a, c, x = gap
            label = ("quota_" if reserved else "idle_") + gap_rule
            y = pay(label, a, c, x)
            samples.add(x, y)
            explored += 1
            _admit(valleys, samples, a, c, x, y)
        else:
            label, a, c, x = proposal
            y = pay(label, a, c, x)
            samples.add(x, y)
            polished += 1
            valley.parabolic = label == "parabolic"
            parabolic += valley.parabolic
            valley.last = step
            valley.count += 1
            if y < values[valley.b]:
                valley.b, valley.stale = x, 0
            else:
                valley.stale += 1
            if valley.count == 12 or valley.stale == stale_limit:
                valleys.remove(valley)

    result = dict(x=best_x, fun=best, physical=calls, logical=calls, cache_hits=0,
                  scout_calls=n, scout_best=scout_best, explore_calls=explored,
                  polish_calls=polished, parabolic_calls=parabolic, anchor_calls=polished-parabolic,
                  evaluations_sha256=evaluated.hexdigest(), trace_sha256=trace.hexdigest())
    if capture:
        result["trace"] = events
    return result
