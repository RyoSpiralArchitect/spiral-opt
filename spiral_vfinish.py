# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ryo Higa and contributors.
"""Frozen 256-call V-finish optimizer, using only Python's standard library.

This single file reproduces the adopted ``experiments.flank_reopen`` rule 119
at the recorded source revision. It accepts a deterministic, finite scalar
objective on a finite bounded interval. The original comparison implementations
remain the reference; no experiment modules or saved result files are read here.

The 208-point scout is followed by at most 48 adaptive evaluations. At B-4 the
observed geometry selects a two- or four-call finish. A frozen rule chooses the
last offer from already paid observations. Every returned incumbent was actually
evaluated. Float-coordinate exhaustion may stop a run before 256 calls.

The adoption evidence concerns the registered synthetic one-dimensional
populations and phases. This is an opt-in experimental policy, without a global
optimality certificate, noise guarantee, or promotion of rejected later rules.
The result schema and hashes intentionally retain the reference policy's names.
"""

from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import heapq
import json
import math
import struct
from types import MappingProxyType

__all__ = ['minimize', 'POLICY_ID', 'REFERENCE_COMMIT', 'SOURCE_SHA256', 'SUPPORTED_PHASES']
POLICY_ID = 'flank-reopen-119'
REFERENCE_COMMIT = 'ba6eaa66a9015b9558fe4938674e2a1d71899679'
SUPPORTED_PHASES = (0.0, -0.25, 0.25, 0.5, -0.375, 0.125, 0.375)
_PHASE_TICKS = (0, -2, 2, 4, -3, 1, 3)
_BUDGET = 256
_PAIR = struct.Struct('>dd')
_FLOAT = struct.Struct('>d')
_GOLDEN_SHORT = (3.0 - math.sqrt(5.0)) / 2.0
_WIDTH_SCALE = 1_000_000

# Source digests are appended at the end of this file. They describe the
# numerical reference and selection records, not a runtime loading mechanism.

# 1. Ordered observations, safeguarded interpolation, and spatial scouting.


# Numerical source: spiral_refine.py


def _minima(values):
    candidates = []
    first = 0
    while first < len(values):
        last = first
        while last + 1 < len(values) and values[last + 1] == values[first]:
            last += 1
        if (first == 0 or values[first - 1] > values[first]) and (last + 1 == len(values) or values[last + 1] > values[first]):
            candidates.append((first + last) // 2)
        first = last + 1
    return sorted(candidates, key=lambda i: (values[i], i))


def _vertex(a, b, c, fa, fb, fc, known):
    """Return an interior minimum of the three-point quadratic, or None."""
    if not a < b < c or fb > min(fa, fc):
        return None
    width = c - a
    y_scale = max(abs(fa), abs(fb), abs(fc))
    if y_scale == 0:
        return None
    l, r = ((b - a) / width, (c - b) / width)
    dl = fa / y_scale - fb / y_scale
    dr = fc / y_scale - fb / y_scale
    denominator = 2 * (r * dl + l * dr)
    if denominator <= 0:
        return None
    fraction = (r * r * dl - l * l * dr) / denominator
    if not -l < fraction < r:
        return None
    x = b + width * fraction
    guard = max(width / 64, 4 * math.ulp(b))
    if not a < x < c or min(x - a, abs(x - b), c - x) <= guard or x in known:
        return None
    return x


# Numerical source: experiments/allocation_sweep/solver.py


@lru_cache(maxsize=16)
def _initial_grid(lo, hi, n):
    span = hi - lo
    probes = tuple((hi if i == n - 1 else min(hi, lo + span * (i / (n - 1))) for i in range(n)))
    xs = tuple(dict.fromkeys(probes))
    bits = (n - 2).bit_length()
    ranks = [int(f'{i:0{bits}b}'[::-1], 2) for i in range(len(xs) - 1)]
    gaps = []
    for a, c, rank in zip(xs, xs[1:], ranks):
        if a < a + (c - a) * 0.5 < c:
            width_bin = round((c - a) / span * (n - 1) * _WIDTH_SCALE)
            gaps.append((-width_bin, rank, a, c))
    return (probes, xs, tuple(ranks), tuple(gaps))


class _ActiveValley:
    __slots__ = ('b', 'count', 'stale', 'last', 'parabolic')

    def __init__(self, b):
        self.b = b
        self.count = self.stale = 0
        self.last = -1
        self.parabolic = False


class _Samples:
    """Sorted paid coordinates and a lazily invalidated heap of unsampled gaps."""

    def __init__(self, xs, values, ranks, gaps, gap_rule, n):
        self.xs, self.values = (list(xs), values)
        self.grid, self.ranks = (xs, ranks)
        self.span, self.n = (xs[-1] - xs[0], n)
        self.low = gap_rule == 'low'
        self.heap = [(w, min(values[a], values[c]) if self.low else 0.0, rank, a, c) for w, rank, a, c in gaps]
        heapq.heapify(self.heap)

    def explore(self):
        while self.heap:
            _, _, _, a, c = heapq.heappop(self.heap)
            i = bisect_left(self.xs, c)
            if self.xs[i - 1] == a:
                return (a, c, a + (c - a) * 0.5)
        return None

    def add(self, x, y):
        i = bisect_left(self.xs, x)
        a, c = (self.xs[i - 1], self.xs[i])
        if not a < x < c:
            raise RuntimeError('new allocation point outside an open gap')
        self.xs.insert(i, x)
        self.values[x] = y
        grid_gap = bisect_left(self.grid, x) - 1
        rank = self.ranks[grid_gap]
        for left, right in ((a, x), (x, c)):
            width = right - left
            if left < left + width * 0.5 < right:
                size = round(width / self.span * (self.n - 1) * _WIDTH_SCALE)
                score = min(self.values[left], self.values[right]) if self.low else 0.0
                heapq.heappush(self.heap, (-size, score, rank, left, right))

    def polish(self, valley):
        b = valley.b
        i = bisect_left(self.xs, b)
        a, c = (self.xs[max(0, i - 1)], self.xs[min(len(self.xs) - 1, i + 1)])
        if not valley.parabolic:
            x = _vertex(a, b, c, self.values[a], self.values[b], self.values[c], self.values)
            if x is not None:
                return ('parabolic', a, c, x)
        longest_first = (a, c) if b - a >= c - b else (c, a)
        for end in longest_first:
            x = b + (end - b) * _GOLDEN_SHORT
            if min(b, end) < x < max(b, end) and x not in self.values:
                return ('anchor_interleave' if valley.parabolic else 'anchor_guard', a, c, x)
        return None


# Numerical source: experiments/allocation_sweep/relief.py


@lru_cache(maxsize=16)
def _spread_grid(lo, hi, n):
    probes, xs, _, old_gaps = _initial_grid(lo, hi, n)
    m = len(xs) - 1
    target = m * (math.sqrt(5) - 1) * 0.5
    if m == 1:
        stride = 1
    else:
        stride = min((i for i in range(1, m) if math.gcd(i, m) == 1), key=lambda i: (abs(i - target), i))
    ranks = [0] * m
    for j in range(m):
        ranks[(m // 2 + j * stride) % m] = j
    left_rank = dict(zip(xs, ranks))
    gaps = tuple(((w, left_rank[a], a, c) for w, _, a, c in old_gaps))
    return (probes, xs, tuple(ranks), gaps)


def _eligible(mode, a, b, c, values, lowest, highest, span):
    """Scale-free local shoulder relief; halve values if the total span overflows."""
    shoulder, bottom = (max(values[a], values[c]), values[b])
    if shoulder <= bottom:
        return False
    if mode == 'any':
        return True
    delta = highest - lowest
    if math.isfinite(delta):
        relief = (shoulder - bottom) / delta
    else:
        relief = (shoulder * 0.5 - bottom * 0.5) / (highest * 0.5 - lowest * 0.5)
    if mode == 'relative':
        return relief >= 1 / 16
    return relief >= 8 * (max(b - a, c - b) / span)


# Numerical source: experiments/phase_slope/__init__.py


@lru_cache(maxsize=32)
def _phase_grid(lo, hi, n, tick):
    if tick == 0:
        return _spread_grid(lo, hi, n)
    span = hi - lo
    xs = (lo, *(lo + span * ((i + tick / 4) / (n - 1)) for i in range(1, n - 1)), hi)
    distinct = tuple(dict.fromkeys(xs))
    m = len(distinct) - 1
    target = m * (math.sqrt(5) - 1) * 0.5
    stride = min((k for k in range(1, m) if math.gcd(k, m) == 1), key=lambda k: (abs(k - target), k), default=1)
    ranks = [0] * m
    for k in range(m):
        ranks[(m // 2 + k * stride) % m] = k
    gaps = tuple(((-round((b - a) / span * (n - 1) * 1000000), rank, a, b) for a, b, rank in zip(distinct, distinct[1:], ranks) if a < a + (b - a) * 0.5 < b))
    return (xs, distinct, tuple(ranks), gaps)


# 2. The frozen B-4 gate. Replay restores only the paid prefix; it never calls
# the external objective for those restored observations.


# Numerical source: experiments/gate_sweep/solver.py


_BASE_FEATURE_NAMES = ('shoulder', 'outer', 'isolation', 'median_depth', 'resolution', 'balance', 'gain4', 'gain12', 'gain24', 'gain_share4', 'vertex_gain')


def _base_cutoff_features(paid_prefix, bounds):
    """Measure the observed best valley at B-4 using its neighbors and incumbent gains.

    The immediate shoulder uses the higher adjacent value, and the outer shoulder
    the lower of the two observations at or just beyond one original grid spacing.
    At a domain boundary the outer shoulder uses the available side. Isolation is
    the gap to the lowest observation at least one grid spacing from the bottom.
    Depths and gains are fractions of the entire observed value range. Resolution
    is the larger adjacent spacing in units of the original scout spacing.
    """
    n_scout = len(paid_prefix) - 44
    if n_scout < 2:
        raise ValueError('a B-4 gate prefix must contain the scout and 44 further calls')
    lo, hi = bounds
    if not lo < hi or not math.isfinite(hi - lo):
        raise ValueError('finite ordered bounds with finite span required')
    values = dict(paid_prefix)
    xs = sorted(values)
    ys = [values[x] for x in xs]
    low, high = (min(ys), max(ys))
    if low == high:
        return dict.fromkeys(_BASE_FEATURE_NAMES, 0.0)
    scale = 1.0 if math.isfinite(high - low) else 0.5
    denom = high * scale - low * scale

    def depth(y):
        return (y * scale - low * scale) / denom
    i = ys.index(low)
    j = i
    while j + 1 < len(ys) and ys[j + 1] == low:
        j += 1
    i = (i + j) // 2
    x = xs[i]
    left, right = (max(0, i - 1), min(len(xs) - 1, i + 1))
    dl, dr = (depth(ys[left]), depth(ys[right]))
    shoulder = max(dl, dr)
    span = hi - lo
    grid = span / (n_scout - 1)
    outer_left = bisect_right(xs, x - grid, 0, i) - 1
    outer_right = bisect_left(xs, x + grid, i + 1)
    sides, distant = ([], [])
    if outer_left >= 0:
        sides.append(ys[outer_left])
        distant.append(min(ys[:outer_left + 1]))
    if outer_right < len(xs):
        sides.append(ys[outer_right])
        distant.append(min(ys[outer_right:]))
    outer = depth(min(sides)) if sides else 0.0
    isolation = depth(min(distant)) if distant else 0.0
    ranked = sorted(ys)
    mid = len(ys) // 2
    median_depth = (depth(ranked[(len(ys) - 1) // 2]) + depth(ranked[mid])) * 0.5
    result = dict(shoulder=shoulder, outer=outer, isolation=isolation, median_depth=median_depth, resolution=max(x - xs[left], xs[right] - x) / span * (n_scout - 1), balance=min(dl, dr) / shoulder if shoulder else 0.0)
    for k in (4, 12, 24):
        result[f'gain{k}'] = depth(min((y for _, y in paid_prefix[:-k])))
    result['gain_share4'] = result['gain4'] / result['gain24'] if result['gain24'] else 0.0
    result['vertex_gain'] = 0.0
    a, c = (xs[left], xs[right])
    proposed = _vertex(a, x, c, ys[left], ys[i], ys[right], values)
    if proposed is not None:
        width = c - a
        u, v, f = ((a - x) / width, (c - x) / width, (proposed - x) / width)
        divisor, rise = max(((u * (u - 2 * f), dl), (v * (v - 2 * f), dr)), key=lambda r: r[0])
        if divisor > 0:
            result['vertex_gain'] = min(1.0, rise * (f * f) / divisor)
    return result


# Numerical source: experiments/gate_correction/solver.py


def _balance(a, b):
    largest = max(a, b)
    return min(a, b) / largest if largest > 0 and min(a, b) > 0 else 0.0


def _cutoff_features(paid, bounds):
    out = _base_cutoff_features(paid, bounds)
    samples = dict(paid)
    xs = sorted(samples)
    ys = [samples[x] for x in xs]
    low, high = (min(ys), max(ys))
    age = next((i for i, (_, y) in enumerate(paid) if y == low))
    out['best_age'] = min(44, len(paid) - 1 - age)
    out['flat_steps'] = sum((a == b for a, b in zip(ys, ys[1:]))) / (len(ys) - 1) if len(ys) > 1 else 1.0
    outer = out['outer']
    out['shoulder_fraction'] = min(1.0, out['shoulder'] / outer) if outer > 0 else 0.0
    start = ys.index(low)
    end = start
    while end + 1 < len(ys) and ys[end + 1] == low:
        end += 1
    i = (start + end) // 2
    left = max(0, i - 1)
    right = min(len(xs) - 1, i + 1)
    dl, dr = (xs[i] - xs[left], xs[right] - xs[i])
    out['spacing_balance'] = _balance(dl, dr)
    scale = 1.0 if high - low < float('inf') else 0.5
    width = xs[right] - xs[left]

    def rise(a, b):
        return ys[b] * scale - ys[a] * scale
    out['slope_balance'] = _balance(rise(i, left) * (dr / width), rise(i, right) * (dl / width)) if width else 0.0

    def straight(side):
        j, k = (i + side, i + 2 * side)
        if not 0 <= k < len(xs):
            return 0.0
        width = abs(xs[k] - xs[i])
        near = abs(xs[j] - xs[i]) / width
        far = abs(xs[k] - xs[j]) / width
        return _balance(rise(i, j) * far, rise(j, k) * near)
    a, b = (straight(-1), straight(1))
    out['one_straight_flank'], out['two_straight_flanks'] = (max(a, b), min(a, b))
    return out


def _applies(clauses, values):
    return clauses is not None and all((values[key] >= v if op == 'ge' else values[key] <= v for key, op, v in clauses))


# Numerical source: experiments/gate_sweep/followup/policy.py


def _in_region(clauses, values):
    for key, op, threshold in clauses:
        if op == 'ge' and values[key] < threshold or (op == 'le' and values[key] > threshold):
            return False
    return True


_PRIOR_REGIONS = (
    (('gain_share4', 'ge', 0.5), ('shoulder', 'ge', 0.25)),
    (('resolution', 'le', 0.03125), ('isolation', 'ge', 0.5)),
)
_ADMIT_REGION = (('best_age', 'le', 16), ('flat_steps', 'le', 0.5))
_VETO_REGION = (('spacing_balance', 'le', 0.25), ('vertex_gain', 'ge', 0.00390625))


def _choose_cutoff(values):
    prior = 4 if any(_in_region(group, values) for group in _PRIOR_REGIONS) else 2
    if prior == 2:
        return 4 if _applies(_ADMIT_REGION, values) else 2
    return 2 if _applies(_VETO_REGION, values) else 4


# Numerical source: experiments/terminal_sweep/solver.py


def _ranked_valleys(samples, lowest, highest, steep):
    if highest == lowest:
        return []
    xs, values = (samples.xs, samples.values)
    minima = _minima([values[x] for x in xs])
    if not steep:
        return [_ActiveValley(xs[i]) for i in minima[:4]]
    found = []
    for i in minima:
        a, b, c = (xs[max(0, i - 1)], xs[i], xs[min(len(xs) - 1, i + 1)])
        if _eligible('steep', a, b, c, values, lowest, highest, samples.span):
            found.append(_ActiveValley(b))
            if len(found) == 4:
                break
    return found


def _admit_dip(valleys, samples, a, c, x, y, lowest, highest, steep):
    values = samples.values
    if y >= min(values[a], values[c]):
        return
    valleys[:] = [v for v in valleys if v.b != a and v.b != c]
    if not steep or _eligible('steep', a, x, c, values, lowest, highest, samples.span):
        valleys.append(_ActiveValley(x))
        valleys.sort(key=lambda v: (values[v.b], v.b))
        del valleys[4:]


class _StartAtFour(Exception):
    """The observation gate selects the four-call terminal state."""


class _LastOffer(Exception):
    """Suspend immediately before the last external objective call."""


def _terminal_prefix(cutoff, fun, bounds, phase):
    """Execute the reference's t2/t4 vertex branch in the same numerical order.

    Intermediate historical report hashes are omitted: the public result hashes
    the complete external observation stream and final decision independently.
    """
    lo, hi = map(float, bounds)
    span = hi - lo
    if not lo < hi or not math.isfinite(span):
        raise ValueError('finite ordered bounds with finite span required')
    n = _BUDGET - 48
    probes, xs, ranks, gaps = _phase_grid(lo, hi, n, phase * 4)
    best, highest, calls = math.inf, -math.inf, 0

    def pay(x):
        nonlocal best, highest, calls
        if calls >= _BUDGET or not lo <= x <= hi:
            raise RuntimeError('out-of-bounds or over-budget terminal sweep')
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError('objective must return a finite scalar')
        calls += 1
        if y < best:
            best = y
        if y > highest:
            highest = y
        return y

    values = {x: pay(x) for x in probes}
    samples = _Samples(xs, values, ranks, gaps, 'wide', n)
    valleys = _ranked_valleys(samples, best, highest, True)
    streak = 0
    for step in range(48):
        terminal = step >= 48 - cutoff
        if step == 48 - cutoff:
            valleys = _ranked_valleys(samples, best, highest, False)
        proposal = None
        while valleys and (terminal or streak < 3):
            valley = min(valleys, key=lambda v: (values[v.b], v.b))
            if terminal:
                valley.parabolic = False
            proposal = samples.polish(valley)
            if proposal is not None:
                break
            valleys.remove(valley)
        if proposal is None:
            gap = samples.explore()
            if gap is None:
                break
            a, c, x = gap
            y = pay(x)
            samples.add(x, y)
            streak = 0
            _admit_dip(valleys, samples, a, c, x, y, best, highest, steep=not terminal)
        else:
            label, a, c, x = proposal
            y = pay(x)
            samples.add(x, y)
            streak += 1
            valley.parabolic = label == 'parabolic'
            valley.count += 1
            if y < values[valley.b]:
                valley.b = x
            if valley.count == (16 if terminal else 12):
                valleys.remove(valley)


def _run_prefix(fun, bounds, phase):
    paid = []

    def before_switch(x):
        y = float(fun(x))
        if len(paid) < _BUDGET - 4:
            paid.append((x, y))
            if len(paid) == _BUDGET - 4:
                if not math.isfinite(y):
                    raise ValueError('objective must return a finite scalar')
                if _choose_cutoff(_cutoff_features(paid, bounds)) == 4:
                    raise _StartAtFour
        return y

    replayed = 0
    try:
        _terminal_prefix(2, before_switch, bounds, phase)
    except _StartAtFour:
        def restore_or_pay(x):
            nonlocal replayed
            if replayed < len(paid):
                expected, y = paid[replayed]
                if _FLOAT.pack(x) != _FLOAT.pack(expected):
                    raise RuntimeError('fixed four-call prefix requested a different coordinate')
                replayed += 1
                return y
            return fun(x)
        _terminal_prefix(4, restore_or_pay, bounds, phase)
        if replayed != len(paid):
            raise RuntimeError('fixed four-call prefix ended during restoration')


# 3. The final-point geometry and the earlier adopted gates. These helpers keep
# every diagnostic used by the reference decision record, including its order.


# Numerical source: experiments/affine_finish/solver.py


@dataclass(frozen=True)
class _ValleyShape:
    left: float
    bottom: float
    right: float
    symmetric: float | None
    lines: float | None
    one: float
    both: float
    radius: float


def _slope_agreement(h1, w1, h2, w2):
    if min(h1, h2, w1, w2) <= 0.0:
        return 0.0
    length = max(w1, w2)
    p, q = (h1 * (w2 / length), h2 * (w1 / length))
    return min(p, q) / max(p, q) if max(p, q) else 0.0


def _base_valley(points, bounds, budget):
    """Fit a strict interior minimum using distinct sorted paid positions."""
    xs = sorted(points)
    if len(xs) < 3:
        return None
    b = min(xs, key=points.__getitem__)
    i = xs.index(b)
    if i == 0 or i + 1 == len(xs):
        return None
    l, r = (xs[i - 1], xs[i + 1])
    y = points[b]
    if min(points[l], points[r]) <= y:
        return None
    high = max(points.values())
    mult = 1.0 if math.isfinite(high - y) else 0.5
    span = high * mult - y * mult

    def height(x):
        return (points[x] * mult - y * mult) / span
    dl, dr, w = (b - l, r - b, r - l)
    hl, hr = (height(l), height(r))
    left_slope, right_slope = (hl * (dr / w), hr * (dl / w))
    sym = None
    if max(left_slope, right_slope) > 0.0:
        if left_slope >= right_slope:
            sym = b + 0.5 * dr * (1.0 - right_slope / left_slope)
        else:
            sym = b - 0.5 * dl * (1.0 - left_slope / right_slope)
    left = right = 0.0
    line_l = line_r = None
    if i >= 2:
        outer = xs[i - 2]
        rise, width = (height(outer) - hl, l - outer)
        left = _slope_agreement(hl, dl, rise, width)
        if rise > 0.0:
            line_l = rise * (w / width)
    if i + 2 < len(xs):
        outer = xs[i + 2]
        rise, width = (height(outer) - hr, outer - r)
        right = _slope_agreement(hr, dr, rise, width)
        if rise > 0.0:
            line_r = rise * (w / width)
    cross = None
    if line_l is not None and line_r is not None and math.isfinite(line_l + line_r) and (line_l + line_r > 0.0):
        u = (hl - hr + line_r) / (line_l + line_r)
        if 0.0 < u < 1.0:
            cross = l + u * w
    radius = max(dl, dr) / (bounds[1] - bounds[0]) * (budget - 49)
    return _ValleyShape(l, b, r, sym, cross, max(left, right), min(left, right), radius)


def _coordinates(shape, points, native):
    """Return one valid scalar per action. Unavailable or already-paid points use the parent's offer."""
    if shape is None:
        return (native,) * len(_ACTIONS)
    v, f = (shape.symmetric, shape.lines)
    blend = v + 0.5 * (f - v) if v is not None and f is not None else None
    proposals = []
    for target in (v, f, blend):
        for fraction in _FRACTIONS:
            x = None if target is None else target if fraction == 1.0 else shape.bottom + (target - shape.bottom) * fraction
            proposals.append(x if x is not None and shape.left < x < shape.right and (x not in points) else native)
    return tuple(proposals)


_FRACTIONS = (0.5, 0.75, 1.0)
_ACTIONS = tuple((model, fraction) for model in ('symmetric', 'lines', 'blend') for fraction in _FRACTIONS)


# Numerical source: experiments/flank_gate/solver.py


@dataclass(frozen=True)
class _FlankShape(_ValleyShape):
    same: float
    across: float
    support: float
    pair: float
    distant: float
    anywhere: float
    chain: float
    exterior: float
    inner: float
    spacing: float
    apex: float
    outer_strength: float


def _compare_slopes(first, second):
    """Return slope agreement and the second slope's share of their sum."""
    a, w = first
    b, v = second
    if min(a, b, w, v) <= 0.0:
        return (0.0, 0.0)
    height, width = (max(a, b), max(w, v))
    p, q = (a / height * (v / width), b / height * (w / width))
    return (min(p, q) / max(p, q), q / (p + q)) if max(p, q) else (0.0, 0.0)


def _flank_valley(points, bounds, budget):
    base = _base_valley(points, bounds, budget)
    if base is None:
        return None
    xs = sorted(points)
    i = xs.index(base.bottom)
    low, high = (points[base.bottom], max(points.values()))
    mult = 0.5 if high - low == float('inf') else 1.0
    scale = high * mult - low * mult

    def height(j):
        return (points[xs[j]] * mult - low * mult) / scale

    def segment(side, distance):
        a, b = (i + side * distance, i + side * (distance + 1))
        if not 0 <= b < len(xs):
            return (0.0, 1.0)
        return (height(b) - height(a), abs(xs[b] - xs[a]))
    left, right = (segment(-1, 0), segment(1, 0))
    l, b, r = (base.left, base.bottom, base.right)
    w = r - l
    steep_left = left[0] * ((r - b) / w) >= right[0] * ((b - l) / w)
    reference = left if steep_left else right
    a, z = (segment(-1, 1), segment(1, 1))
    al, ar = (_compare_slopes(reference, a), _compare_slopes(reference, z))
    dl = _compare_slopes(reference, segment(-1, 2))[0]
    dr = _compare_slopes(reference, segment(1, 2))[0]
    same, across = (al[0], ar[0]) if steep_left else (ar[0], al[0])
    support, distant = (max(same, across), max(dl, dr))
    apex = max(0.0, 1.0 - abs(base.symmetric - base.lines) / w) if base.symmetric is not None and base.lines is not None else 0.0
    return _FlankShape(**asdict(base), same=same, across=across, support=support, pair=min(same, across), distant=distant, anywhere=max(support, distant), chain=max(min(al[0], dl), min(ar[0], dr)), exterior=_compare_slopes(a, z)[0], inner=_compare_slopes(left, right)[0], spacing=min(b - l, r - b) / max(b - l, r - b), apex=apex, outer_strength=max(al[1], ar[1]))


def _accepts_height(groups, shape):
    return shape is not None and any((all((getattr(shape, k) >= t if op == 'ge' else getattr(shape, k) <= t for k, op, t in group)) for group in groups))


# Numerical source: experiments/flank_height/solver.py


@dataclass(frozen=True)
class _HeightShape(_FlankShape):
    edge_height: float


def _height_valley(points, bounds, budget):
    shape = _flank_valley(points, bounds, budget)
    if shape is None:
        return None
    xs = sorted(points)
    i = xs.index(shape.bottom)
    low = points[shape.bottom]
    high = max(points.values())
    factor = 0.5 if high - low == float('inf') else 1.0
    span = high * factor - low * factor
    height = max(((points[xs[j]] * factor - low * factor) / span for j in (i - 2, i + 2) if 0 <= j < len(xs)), default=0.0)
    return _HeightShape(**asdict(shape), edge_height=height)


# Numerical source: experiments/three_valleys/__init__.py


def _count_valleys(points, bounds, budget):
    """Count separated descents and recoveries in x order using B−1 paid points."""
    ordered = sorted(points)
    low, high = (min(points.values()), max(points.values()))
    scale = 0.5 if high - low == float('inf') else 1.0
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


# Numerical source: experiments/local_ripple/geometry.py


_LOCAL_METRICS = ('backtrack', 'slope_rebound', 'bottom_curvature', 'peak_curvature')


def _local_shape_features(points, bounds, budget, radius):
    """Use outward samples up to radius scout spacings and resolve coordinates at radius/64."""
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    bottom = xs[i]
    low = points[bottom]
    high = max(points.values())
    factor = 1.0 if math.isfinite(high - low) else 0.5
    span = high * factor - low * factor
    if not span:
        return (0.0,) * 4
    spacing = (bounds[1] - bounds[0]) / (budget - 49)
    backtrack = rebound = peak_curvature = 0.0
    near = []
    for side in (-1, 1):
        distances, heights, slopes = ([0.0], [0.0], [])
        peak = 0.0
        for j in range(i + side, len(xs) if side > 0 else -1, side):
            distance = abs(xs[j] - bottom) / spacing
            if distance > radius:
                break
            step = distance - distances[-1]
            if step < radius / 64:
                continue
            y = (points[xs[j]] * factor - low * factor) / span
            slope = (y - heights[-1]) / step
            if slopes:
                curvature = 2 * abs(slope - slopes[-1]) / (distance - distances[-2])
                peak_curvature = max(peak_curvature, curvature)
            backtrack = max(backtrack, peak - y)
            peak = max(peak, y)
            distances.append(distance)
            heights.append(y)
            slopes.append(slope)
        near.append((distances[1], slopes[0]) if slopes else None)
        magnitude = max(map(abs, slopes), default=0.0)
        if len(slopes) >= 3 and magnitude:
            left_peak = slopes[0]
            suffix = slopes.copy()
            for j in range(len(slopes) - 2, -1, -1):
                suffix[j] = max(suffix[j], suffix[j + 1])
            for j in range(1, len(slopes) - 1):
                rebound = max(rebound, (min(left_peak, suffix[j + 1]) - slopes[j]) / magnitude)
                left_peak = max(left_peak, slopes[j])
    curvature = 0.0
    if near[0] is not None and near[1] is not None:
        (dl, sl), (dr, sr) = near
        curvature = 2 * (sl + sr) / (dl + dr)
    return (backtrack, rebound, curvature, max(curvature, peak_curvature))


def _local_mask(rule, values):
    return sum((1 << i for i, (key, t) in enumerate(rule[1]) if values[_LOCAL_METRICS.index(key)] >= t))


_HEIGHT_RULE = ((('edge_height', 'le', 0.97), ('outer_strength', 'le', 0.75)),
                (('radius', 'ge', 0.45), ('across', 'ge', 0.8)))
_LOCAL_RADIUS = 1.0
_LOCAL_ATOMS = (('peak_curvature', 64),)


# Numerical source: experiments/local_ripple/__init__.py


@dataclass(frozen=True)
class _LocalShape(_HeightShape):
    valleys: int
    local_features: tuple | None
    local_atom_mask: int
    use_v: bool


def _local_valley(points, bounds, budget):
    shape = _height_valley(points, bounds, budget)
    if shape is None:
        return None
    h = _accepts_height(_HEIGHT_RULE, shape)
    count = _count_valleys(points, bounds, budget) if budget in (256, 512) else 0
    checked = budget == 256 and (not h) and (count >= 3)
    values = _local_shape_features(points, bounds, budget, _LOCAL_RADIUS) if checked else None
    passed = _local_mask((_LOCAL_RADIUS, _LOCAL_ATOMS), values) if checked else 0
    use_v = h or (budget == 512 and count >= 3) or bool(passed)
    return _LocalShape(**vars(shape), valleys=count, local_features=values, local_atom_mask=passed, use_v=use_v)


# Numerical source: experiments/veto_finish/geometry.py


_VETO_METRICS = ('toward_linearity', 'away_linearity', 'inner_balance', 'separation', 'quadratic_preference', 'parent_offset')


def _veto_accepts(terms, values):
    if not terms:
        return False
    for metric, op, level in terms:
        x = values[_VETO_METRICS.index(metric)]
        if not (x <= level if op == 'le' else x >= level):
            return False
    return True


def _veto_features(points, native, v):
    """Called only for a guarded, distinct V offer with a strict paid interior minimum."""
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    left, bottom, right = xs[i - 1:i + 2]
    width = right - left
    lo, hi = (points[bottom], max(points.values()))
    factor = 1.0 if math.isfinite(hi - lo) else 0.5
    span = hi * factor - lo * factor

    def height(j):
        return (points[xs[j]] * factor - lo * factor) / span

    def linearity(side):
        j, k = (i + side, i + 2 * side)
        if k < 0 or k >= len(xs):
            return 0.0
        rise = height(k) - height(j)
        if rise <= 0.0:
            return 0.0
        a, b = (abs(xs[j] - bottom), abs(xs[k] - xs[j]))
        scale = max(a, b)
        inner, outer = (height(j) * (b / scale), rise * (a / scale))
        return min(inner, outer) / max(inner, outer) if max(inner, outer) else 0.0
    u = (bottom - left) / width
    w = (right - bottom) / width
    sl, sr = (height(i - 1) * w, height(i + 1) * u)
    total = sl + sr
    q = u + 0.5 * (w * (sl / total) - u * (sr / total)) if total else u
    p = max(-1.0, min(2.0, (native - left) / width))
    z = (v - left) / width
    dv, dp = (abs(z - q), abs(p - q))
    toward = 1 if v > bottom else -1
    return (linearity(toward), linearity(-toward), min(sl, sr) / max(sl, sr) if max(sl, sr) else 0.0, min(1.0, abs(p - z)), dv / (dv + dp) if dv + dp else 0.5, min(1.0, abs(p - u)))


# Numerical source: experiments/bilateral_finish/geometry.py


_BILATERAL_MODELS = ('inner', 'apex', 'chain')


_BILATERAL_DEPTHS = (1, 2, 3)


_BILATERAL_SPECS = tuple(((model, depth) for model in _BILATERAL_MODELS for depth in _BILATERAL_DEPTHS if (model, depth) != ('chain', 1)))


@dataclass(frozen=True)
class _BilateralRule:
    model: str
    toward_depth: int
    away_depth: int
    ordered: bool
    a: float
    b: float


def _match_slopes(p, q):
    rise, width = p
    other, length = q
    if min(rise, width, other, length) <= 0.0:
        return 0.0
    scale = max(width, length)
    u = rise * (length / scale)
    v = other * (width / scale)
    return min(u, v) / max(u, v) if max(u, v) > 0.0 else 0.0


def _bilateral_evidence(points, v):
    """Return a toward/away pair for every reference model and exterior depth."""
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    bottom = xs[i]
    low, high = (points[bottom], max(points.values()))
    factor = 1.0 if math.isfinite(high - low) else 0.5
    span = high * factor - low * factor

    def height(j):
        return (points[xs[j]] * factor - low * factor) / span
    toward = 1 if v > bottom else -1

    def flank(side):
        segments = []
        for k in range(4):
            j = i + side * k
            end = j + side
            if not (0 <= j < len(xs) and 0 <= end < len(xs)):
                segments.append((0.0, 1.0))
            else:
                segments.append((height(end) - height(j), abs(xs[end] - xs[j])))
        return segments
    sides = (flank(toward), flank(-toward))
    p, q = (side[0] for side in sides)
    w = max(p[1], q[1])
    steep = p if p[0] * (q[1] / w) >= q[0] * (p[1] / w) else q
    rows = []
    for model, depth in _BILATERAL_SPECS:
        pair = []
        for seg in sides:
            ratios = []
            for j in range(1, depth + 1):
                reference = steep if model == 'apex' else seg[j - 1] if model == 'chain' else seg[0]
                ratios.append(_match_slopes(reference, seg[j]))
            pair.append(min(ratios))
        rows.append(tuple(pair))
    return tuple(rows)


def _bilateral_retains(rule, values):
    if rule is None:
        return False
    x = values[_BILATERAL_SPECS.index((rule.model, rule.toward_depth))][0]
    y = values[_BILATERAL_SPECS.index((rule.model, rule.away_depth))][1]
    if rule.ordered:
        x, y = sorted((x, y))
    return x >= rule.a and y >= rule.b


# Numerical source: experiments/plateau_finish/geometry.py


_PLATEAU_STARTS = (2, 3, 4)


_PLATEAU_LENGTHS = (1, 2, 3, 4, 6, 8)


_PLATEAU_MODELS = (('flat', None, 0.0, 0.0), ('wing-exact', 0, 2 ** (-20), 0.0), ('wing-close', 0, 1 / 64, 0.0), ('pair-exact', 1, 2 ** (-20), 0.0), ('pair-close', 1, 1 / 256, 0.0), ('pair-loose', 1, 1 / 16, 0.0), ('wing-witness', 0, 1 / 256, 1 / 4096), ('pair-witness', 1, 1 / 256, 1 / 4096), ('pair-clear', 1, 1 / 64, 1 / 32), ('pair-advantage', 1, 1 / 8, 1 / 8))


_PLATEAU_FIELDS = 5 + 2 * len(_PLATEAU_LENGTHS)


_PLATEAU_INVALID = -1.0


@dataclass(frozen=True)
class _PlateauRule:
    start: int
    length: int
    tolerance: float
    extent: float
    support: str
    model: str


def _plateau_features(points, v):
    """Six rows, V-facing then opposite, with plateau origins two to four samples out."""
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    bottom = xs[i]
    low, high = (points[bottom], max(points.values()))
    invalid = (_PLATEAU_INVALID,) * _PLATEAU_FIELDS
    if not 0 < i < len(xs) - 1 or high == low:
        return (invalid,) * 6
    f = 1.0 if math.isfinite(high - low) else 0.5
    span = high * f - low * f
    width = xs[i + 1] - xs[i - 1]

    def point(j):
        return ((xs[j] - bottom) / width, (points[xs[j]] * f - low * f) / span)
    left, yl = point(i - 1)
    right, yr = point(i + 1)
    m1, m2 = (yl / -left, yr / right)
    slope = max(m1, m2)
    if slope <= 0.0:
        return (invalid,) * 6
    vertex = (v - bottom) / width
    qa = (m1 + m2) / (right - left)
    qb = m2 - qa * right
    toward = 1 if v > bottom else -1

    def side(sign):
        return [point(i + sign * j) for j in range(13) if 0 <= i + sign * j < len(xs)]
    sides = (side(toward), side(-toward))

    def errors(samples, cap):
        ev = eq = 0.0
        for t, y in samples:
            pv = slope * (abs(t - vertex) - abs(vertex))
            pq = t * (qa * t + qb)
            ev = max(ev, abs(y - min(cap, pv)) / cap)
            eq = max(eq, abs(y - min(cap, pq)) / cap)
        return (ev, eq)
    rows = []
    for flank in sides:
        for start in _PLATEAU_STARTS:
            if len(flank) <= start or flank[start][1] <= 0.0:
                rows.append(invalid)
                continue
            x, cap = flank[start]
            half = cap / slope + abs(vertex)
            wing = errors(flank[2:start + 1], cap)
            pair = errors(sides[0][2:5] + sides[1][2:5], cap) if min(map(len, sides)) >= 5 else (_PLATEAU_INVALID, _PLATEAU_INVALID)
            flats = []
            spans = []
            for length in _PLATEAU_LENGTHS:
                end = start + length
                if end >= len(flank):
                    flats.append(_PLATEAU_INVALID)
                    spans.append(_PLATEAU_INVALID)
                    continue
                seg = flank[start:end + 1]
                flats.append(max((abs((b - a) / (u - t)) / slope for (t, a), (u, b) in zip(seg, seg[1:]))))
                spans.append(abs(flank[end][0] - x) / half)
            rows.append((cap, *wing, *pair, *flats, *spans))
    return tuple(rows)


def _plateau_accepts(rule, rows):
    if rule is None:
        return False
    idx = _PLATEAU_LENGTHS.index(rule.length)
    _, scope, limit, adv = next((m for m in _PLATEAU_MODELS if m[0] == rule.model))

    def side(group):
        for start, row in zip(_PLATEAU_STARTS, group, strict=True):
            cap = row[0]
            flat = row[5 + idx]
            extent = row[5 + len(_PLATEAU_LENGTHS) + idx]
            if start > rule.start or cap <= 0 or (not 0 <= flat <= rule.tolerance) or (extent < rule.extent):
                continue
            if scope is not None:
                ev, eq = row[1 + 2 * scope:3 + 2 * scope]
                if not 0 <= ev <= limit or (adv and eq - ev < adv):
                    continue
            return True
        return False
    a, b = (side(rows[:3]), side(rows[3:]))
    return {'both': a and b, 'either': a or b, 'toward': a, 'away': b}[rule.support]


# Numerical source: experiments/short_flank/geometry.py


_SHORT_MISSING = (-1.0, -1.0, -1.0, -1.0)


@dataclass(frozen=True)
class _ShortRule:
    depth: int
    mode: str
    units: str
    reach: float
    tolerance: float
    guard: str
    drift: float


@dataclass(frozen=True)
class _FlankProfile:
    status: int
    long_side: int
    long_span: float
    short_span: float
    long_slope: float
    short_slope: float
    runs: tuple


def _flank_profile(points, v, previous_rows):
    """Fix the roles at the initial 2→3 interval before inspecting any more points."""
    flanks = (previous_rows[0], previous_rows[3])
    if any((row[0] <= 0.0 or row[5] < 0.0 or row[11] < 0.0 for row in flanks)):
        return _FlankProfile(0, 2, -1.0, -1.0, -1.0, -1.0, ())
    which = int(flanks[1][11] > flanks[0][11])
    long, short = (flanks[which], flanks[1 - which])
    identity = (which, long[11], short[11], long[5], short[5])
    status = 1 if long[11] == short[11] else 2 if long[11] < 4.0 else 3 if long[5] != 0.0 else 4
    if status != 4:
        return _FlankProfile(status, *identity, ())
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    bottom = xs[i]
    low, high = (points[bottom], max(points.values()))
    factor = 1.0 if math.isfinite(high - low) else 0.5
    yrange = high * factor - low * factor
    width = xs[i + 1] - xs[i - 1]

    def point(j):
        return ((xs[j] - bottom) / width, (points[xs[j]] * factor - low * factor) / yrange)
    left, yl = point(i - 1)
    right, yr = point(i + 1)
    steep = max(yl / -left, yr / right)
    vertex = (v - bottom) / width
    toward = 1 if v > bottom else -1
    sign = toward if which == 1 else -toward
    origin, cap = point(i + 2 * sign)
    half = cap / steep + abs(vertex)
    x0, y0 = (origin, cap)
    max_slope = own = 0.0
    common = abs(cap - long[0]) / max(cap, long[0])
    rows = []
    for depth in range(1, _SHORT_MAX_DEPTH + 1):
        j = i + (2 + depth) * sign
        if not 0 <= j < len(xs):
            rows.extend([_SHORT_MISSING] * (_SHORT_MAX_DEPTH - depth + 1))
            break
        x, y = point(j)
        max_slope = max(max_slope, abs((y - y0) / (x - x0)) / steep)
        own = max(own, abs(y - cap) / cap)
        common = max(common, abs(y - long[0]) / max(cap, long[0]))
        rows.append((abs(x - origin) / half, max_slope, own, common))
        x0, y0 = (x, y)
    return _FlankProfile(4, *identity, tuple(rows))


def _short_decision(rule, p):
    """Return the first accepted short-side interval count, or zero for the incumbent."""
    if rule is None or p.status != 4:
        return 0
    target = rule.reach if rule.units == 'half' else rule.reach * p.long_span
    if p.short_span >= target:
        return 0
    depths = (rule.depth,) if rule.mode == 'exact' else range(2, rule.depth + 1)
    for d in depths:
        span, slope, own, common = p.runs[d - 1]
        if span < target or not 0.0 <= slope <= rule.tolerance:
            continue
        if rule.guard == 'own' and own > rule.drift or (rule.guard == 'common' and common > rule.drift):
            continue
        return d
    return 0


# Numerical source: experiments/inner_band/geometry.py


_INNER_FIELDS = ('toward_height', 'away_height', 'inner_slope_balance', 'apex_depth_fraction', 'toward_slope_match', 'away_slope_match', 'clipped_v_error', 'clipped_quadratic_error', 'vertex_separation', 'bracket_rise_fraction')


_INNER_GRID = 2048


_INNER_EXTERIOR = len(_INNER_FIELDS)


def _in_band(profile):
    if profile is None or profile.status != 4 or profile.short_span >= 6.5:
        return False
    span, slope, _, _ = profile.runs[1]
    return slope == 0.0 and 6.5 <= span < 7.0


def _inner_shape(points, vertex):
    """Use the best paid point, its two nearest neighbors on each side and the proposed V apex."""
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    if i < 2 or i + 2 >= len(xs):
        return None
    window = xs[i - 2:i + 3]
    ys = [points[x] for x in window]
    low, high = (ys[2], max(ys))
    factor = 1.0 if math.isfinite(high - low) else 0.5
    height_scale = high * factor - low * factor
    width = window[3] - window[1]
    if height_scale <= 0.0 or not math.isfinite(width) or width <= 0.0:
        return None
    x = [(v - window[2]) / width for v in window]
    y = [(v * factor - low * factor) / height_scale for v in ys]
    if min(y[0], y[1], y[3], y[4]) <= 0.0:
        return None
    left, right = (y[1] / -x[1], y[3] / x[3])
    slope = max(left, right)
    apex = (vertex - window[2]) / width
    if not x[1] < apex < x[3] or not math.isfinite(slope):
        return None
    fall = slope * abs(apex)
    cap = 0.5 * (y[0] + y[4])
    qa = (left + right) / (x[3] - x[1])
    qb = right - qa * x[3]
    if not math.isfinite(qa) or qa <= 0.0:
        return None
    toward, away = ((3, 4), (1, 0)) if apex > 0.0 else ((1, 0), (3, 4))

    def flank(j, k):
        outer = (y[k] - y[j]) / abs(x[k] - x[j])
        match = min(outer, slope) / max(outer, slope) if outer > 0.0 else 0.0
        return (min(1.0, y[j] / y[k]), match)
    th, tm = flank(*toward)
    ah, am = flank(*away)
    ev = eq = 0.0
    for j, k in (toward, away):
        for t in (j, k):
            pv = slope * (abs(x[t] - apex) - abs(apex))
            pq = x[t] * (qa * x[t] + qb)
            ev = max(ev, abs(y[t] - min(pv, y[k])) / y[k])
            eq = max(eq, abs(y[t] - min(pq, y[k])) / y[k])
    values = (th, ah, min(left, right) / slope, fall / (cap + fall), tm, am, ev / (1.0 + ev), eq / (1.0 + eq), min(1.0, abs(apex + qb / (2 * qa))), slope / (slope + cap + fall))
    return values if all((math.isfinite(v) and 0.0 <= v <= 1.0 for v in values)) else None


@dataclass(frozen=True, order=True)
class _InnerWindow:
    field: int
    low: int
    high: int

    def bounds(self, expanded=False):
        pad = (self.high - self.low) / 4 if expanded else 0.0
        return (max(0.0, (self.low - pad) / _INNER_GRID), min(1.0, (self.high + pad) / _INNER_GRID))

    def accepts(self, value, expanded=False):
        low, high = self.bounds(expanded)
        return low <= value and (value < high or (high == 1.0 and value == 1.0))


def _inner_accepts(name, rule, values, span):
    if name == 'parent':
        return False
    if name == 'whole-band':
        return True
    for window in rule:
        if window.field == _INNER_EXTERIOR:
            value = (span - 6.5) / 0.5
        elif values is None:
            return False
        else:
            value = values[window.field]
        if not window.accepts(value):
            return False
    return True


_VETO_TERMS = (('inner_balance', 'ge', 0.5), ('quadratic_preference', 'ge', 0.375))
_BILATERAL_RULE = _BilateralRule('apex', 1, 1, True, 2**-20, 1 - 2**-20)
_PLATEAU_RULE = _PlateauRule(2, 1, 0.0, 4.0, 'both', 'flat')
_SHORT_MAX_DEPTH = 24
_SHORT_RULE = _ShortRule(2, 'exact', 'half', 10.0, 0.0, 'none', 0.0)
_INNER_RULES = MappingProxyType({
    'inner_shape': ('bracket_rise_fraction-1088-1216', (_InnerWindow(9, 1088, 1216),)),
    'exterior_window': ('exterior_span-1000-1016', (_InnerWindow(10, 1000, 1016),)),
    'whole_band': ('whole-band', ()),
})


# Numerical source: experiments/short_flank/__init__.py


class _ShortFlankDecision:
    """Supply the incumbent's plateau test with a final fallback, scoped to one run."""

    def __init__(self):
        self.points = None
        self.vertex = None
        self.prior_kept = False
        self.profile = None
        self.accepted_depth = 0

    def features(self, points, v):
        self.points, self.vertex = (points, v)
        return _plateau_features(points, v)

    def accepts(self, rule, rows):
        self.prior_kept = _plateau_accepts(rule, rows)
        if self.prior_kept:
            return True
        self.profile = _flank_profile(self.points, self.vertex, rows)
        self.accepted_depth = _short_decision(_SHORT_RULE, self.profile)
        return self.accepted_depth > 0


# Numerical source: experiments/inner_band/__init__.py


class _BandDecision(_ShortFlankDecision):

    def __init__(self, mode, budget):
        super().__init__()
        self.mode = mode
        self.budget = budget
        self.in_band = False
        self.shape = None
        self.choices = dict.fromkeys(_INNER_RULES, False)

    def accepts(self, rule, rows):
        if super().accepts(rule, rows):
            return True
        self.in_band = self.budget == 256 and _in_band(self.profile)
        if self.in_band:
            self.shape = _inner_shape(self.points, self.vertex)
            span = self.profile.runs[1][0]
            self.choices = {key: _inner_accepts(name, windows, self.shape, span) for key, (name, windows) in _INNER_RULES.items()}
        return self.choices[self.mode]


# Numerical source: experiments/long_slope/geometry.py


def _long_observed(points, vertex, profile):
    """Return the signed ratio and the two paid points in outward order."""
    if profile is None or profile.status != 3:
        return None
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    toward = 1 if vertex > xs[i] else -1
    step = toward if profile.long_side == 0 else -toward
    near, far = (xs[i + 2 * step], xs[i + 3 * step])
    y0, y1 = (points[near], points[far])
    assert y0 != y1 and profile.long_slope > 0.0
    ratio = profile.long_slope if y1 > y0 else -profile.long_slope
    return (ratio, near, y0, far, y1)


# Numerical source: experiments/long_slope/fine.py


_FINE_ORIGIN = 2.0 ** (-48)


_FINE_STEP = 2.0 ** (-60)


def _fine_edge(k):
    return _FINE_ORIGIN + k * _FINE_STEP


@dataclass(frozen=True)
class _FineRule:
    low: int
    high: int

    def accepts(self, ratio, expanded=False):
        if ratio is None or self.low == self.high:
            return False
        return _fine_edge(self.low - int(expanded)) < ratio <= _fine_edge(self.high + int(expanded))


_FINE_RULE = _FineRule(3481, 3587)
_RAW_LOW = float.fromhex('0x1.de2b851eb84f5p-48')
_RAW_HIGH = float.fromhex('0x1.de2b851eb84fcp-48')


def _accepts_raw(ratio):
    return ratio is not None and _RAW_LOW <= ratio <= _RAW_HIGH


def _describe(points, bounds, native):
    shape = _local_valley(points, bounds, _BUDGET)
    offers = _coordinates(shape, points, native)
    vertex = offers[_ACTIONS.index(('symmetric', 1.0))]
    curvature = bool(shape and shape.use_v)
    veto = bilateral = False
    parent = curvature
    interval = None
    if shape and shape.local_atom_mask and vertex != native:
        veto = _veto_accepts(_VETO_TERMS, _veto_features(points, native, vertex))
        if veto:
            bilateral = _bilateral_retains(_BILATERAL_RULE, _bilateral_evidence(points, vertex))
            if not bilateral:
                band = _BandDecision('exterior_window', _BUDGET)
                parent = band.accepts(_PLATEAU_RULE, band.features(points, vertex))
                if not parent:
                    interval = _long_observed(points, vertex, band.profile)
    measured = None
    if interval is not None:
        normalized, x0, y0, x1, y1 = interval
        xs = sorted(points)
        i = xs.index(shape.bottom)
        l, b, h = xs[i-1:i+2]
        inner = max((points[l]-points[b])/(b-l), (points[h]-points[b])/(h-b))
        if inner > 0:
            raw = (y1-y0)/abs(x1-x0)/inner
            if math.isfinite(raw):
                measured = (normalized, raw, l, points[l], b, points[b], h, points[h], x0, y0, x1, y1)
    fine = interval is not None and _FINE_RULE.accepts(interval[0])
    raw = measured is not None and _accepts_raw(measured[1])
    return dict(native=native, vertex=vertex, curvature=curvature, veto=veto, bilateral=bilateral,
                exterior=parent, eligible=interval is not None, fine_add=fine, raw_add=raw, geometry=measured)


# 4. Observation-only background support and the adopted flank-reopen rule.


# Numerical source: experiments/valley_scale/rules.py


_MISSING_BASIN = -9.0


def _valley_features(points, vertex):
    xs = sorted(points)
    ys = [points[x] for x in xs]
    i = min(range(len(xs)), key=ys.__getitem__)
    b, y = (xs[i], ys[i])
    ml = (ys[i - 1] - y) / (b - xs[i - 1])
    mr = (ys[i + 1] - y) / (xs[i + 1] - b)
    steep = max(ml, mr)
    apex = y - steep * abs(vertex - b)
    high = max(ys)
    relief = high - apex
    caps = [max(ys[i + 2 * j], ys[i + 3 * j]) for j in (-1, 1)]
    half_width = (min(caps) - apex) / steep
    if half_width <= 0.0 or relief <= 0.0:
        raise ValueError('a valid shoulder and a strict inner minimum are required')
    span = (xs[i + 1] - xs[i - 1]) / half_width
    fit = 0.0
    for sign, cap in zip((-1, 1), caps):
        for step in (2, 3):
            j = i + sign * step
            predicted = min(cap, apex + steep * abs(xs[j] - vertex))
            fit = max(fit, abs(ys[j] - predicted) / relief)
    floors = []
    for j in range(1, len(xs) - 1):
        if abs(j - i) < 4 or not ys[j] < min(ys[j - 1], ys[j + 1]):
            continue
        dl, dr = (xs[j] - xs[j - 1], xs[j + 1] - xs[j])
        a = (ys[j - 1] - ys[j]) / dl
        c = (ys[j + 1] - ys[j]) / dr
        curvature = (a + c) / (dl + dr)
        gradient = c - curvature * dr
        offset = -0.5 * gradient / curvature
        floor = ys[j] + 0.5 * gradient * offset if -dl < offset < dr else ys[j]
        floors.append(floor)
    ratio, midpoint = (_MISSING_BASIN, 2.0)
    if floors and min(floors) < high:
        alt = min(floors)
        ratio = (apex - alt) / (high - alt)
        midpoint = min((abs(high - f - (f - apex)) / relief for f in floors))
    return ((steep, min(ml, mr) / steep, span, fit, ratio, midpoint), apex)


# Numerical source: experiments/valley_scale/shoulder.py


_SHOULDER_TOLS = tuple((2.0 ** (-i) for i in (46, 36, 26, 18, 12, 8)))


def _shoulder_features(points, apex):
    xs = sorted(points)
    ys = [points[x] for x in xs]
    b = min(range(len(xs)), key=ys.__getitem__)
    high = max(ys)
    depth = high - apex
    z = [math.log((high - y) / depth) if high > y else None for y in ys]
    out = [2.0] * 12
    for k in range(len(xs) - 3):
        if not (k + 3 < b - 3 or k > b + 3):
            continue
        zz = z[k:k + 4]
        if any((v is None for v in zz)):
            continue
        rising = zz[0] < zz[1] < zz[2] < zz[3]
        if not rising and (not zz[0] > zz[1] > zz[2] > zz[3]):
            continue
        for reverse in (False, True):
            i = k + 3 if reverse else k
            step = -1 if reverse else 1
            span = xs[i + 3 * step] - xs[i]
            t = (xs[i + step] - xs[i]) / span
            u = (xs[i + 2 * step] - xs[i]) / span
            a, b1, c, d = (z[i + j * step] for j in range(4))
            slope = (b1 - a) / t
            qa = ((c - b1) / (u - t) - slope) / u
            if qa >= 0.0:
                continue
            qb = slope - qa * t
            peak = -0.5 * qb / qa
            if not (1.0 < peak <= 9.0 if d > a else -8.0 <= peak < 0.0):
                continue
            residual = abs(a + (qa + qb) - d)
            if residual > _SHOULDER_TOLS[-1]:
                continue
            height = a + 0.5 * qb * peak
            if height >= 1.0:
                continue
            error = abs(2.0 * math.exp(height) - 1.0)
            for j, tol in enumerate(_SHOULDER_TOLS):
                if residual <= tol:
                    idx = 6 * int(rising) + j
                    out[idx] = min(out[idx], error)
    return tuple(out)


_REOPEN_TOLERANCES = tuple(2.0**-p for p in (46, 36, 26))
_BASIN_REFERENCE = -0.4285714285714286
_CLOSED_STATUSES = (0, 1, 2, 4)


# Numerical source: experiments/flank_reopen/__init__.py


def _reopen_evidence(points, vertex):
    """Encode the 19 frozen observation tests; bit zero is the unconditional control."""
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    if i < 3 or i + 3 >= len(xs):
        return 1
    try:
        f, apex = _valley_features(points, vertex)
        if not all((math.isfinite(x) for x in (*f, apex))):
            return 1
        wing = _shoulder_features(points, apex)
    except (ArithmeticError, ValueError):
        return 1
    basin_reference = _BASIN_REFERENCE
    bits = 1
    for k, tol in enumerate(_REOPEN_TOLERANCES):
        basin = f[4] != _MISSING_BASIN and abs(f[4] - basin_reference) <= tol
        left, right = (wing[k] <= tol, wing[6 + k] <= tol)
        one = left or right
        tests = (f[3] <= tol, basin, one, left and right, basin or one, basin and one)
        for j, ok in enumerate(tests):
            bits |= int(ok) << 1 + 3 * j + k
    return bits


def _reopen_route(points, bounds, native):
    d = _describe(points, bounds, native)
    closed = d['curvature'] and d['veto'] and (not d['bilateral']) and (not d['exterior']) and (not d['eligible']) and (d['native'] != d['vertex'])
    flags = int(d['exterior']) | int(d['eligible']) << 1 | int(d['fine_add']) << 2 | int(d['raw_add']) << 3
    bits = _reopen_evidence(points, d['vertex']) if closed or d['eligible'] else 0
    previous = bool(d['exterior'] or (d['eligible'] and bits & 1 << 13))
    status = 255
    geometry = ()
    if closed:
        feature_rows = _plateau_features(points, d['vertex'])
        p = _flank_profile(points, d['vertex'], feature_rows)
        status = p.status
        if status not in _CLOSED_STATUSES:
            raise ValueError('inconsistent closed flank')
        two = p.runs[1][:2] if status == 4 else (-1.0, -1.0)
        geometry = (p.long_span, p.short_span, p.long_slope, p.short_slope, *two)
    return dict(offer=d, flags=flags, status=status, bits=bits, parent_v=previous, geometry=geometry)


def minimize(fun, bounds, budget=256, phase=0.125, capture=False):
    """Return the best evaluated point under the adopted fixed policy.

    ``fun`` must be a deterministic scalar callback returning finite values.
    ``bounds`` contains two finite, ordered values with finite width. Only an
    integer ``budget=256`` and the seven ``SUPPORTED_PHASES`` are accepted.
    Validation precedes the first objective call. Exceptions propagate.

    ``physical`` and ``logical`` both count actual external objective calls.
    Restoring the B-4 prefix performs no additional external calls. A repeated
    grid coordinate caused by rounding is still evaluated and charged. The
    first observed minimum wins ties. With ``capture=True``, ``observations``
    gives the ordered, paid binary64 coordinate/value pairs.

    ``evaluations_sha256`` hashes their concatenated big-endian binary64
    encoding. ``decision_sha256`` hashes the reference's canonical JSON
    decision, and ``trace_sha256`` binds both under its original policy tag.
    This exact schema permits direct equality checks with flank-reopen 119.
    """
    if type(budget) is not int or budget != _BUDGET or phase * 8 not in _PHASE_TICKS:
        raise ValueError('choose a registered scout phase and budget 256')
    bounds = tuple(map(float, bounds))
    paid = []

    def pay(x):
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError('finite objective required')
        paid.append((x, y))
        return y

    def ask(x):
        if len(paid) == 255:
            raise _LastOffer(x)
        return pay(x)

    info = dict(rule=119, phase=phase, budget=budget, bounds=bounds)
    try:
        _run_prefix(ask, bounds, phase)
    except _LastOffer as last:
        decision = _reopen_route(dict(paid), bounds, last.args[0])
        # Frozen rule 119: one supported exterior flank, tolerance 2**-46,
        # in the registered equal-extent, short-long, or flat-long statuses.
        extra = decision['status'] in (1, 2, 4) and bool(decision['bits'] & (1 << 7))
        use = decision['parent_v'] or extra
        info.update(decision, extra=extra, use_v=use)
        pay(decision['offer']['vertex'] if use else decision['offer']['native'])
    trace = b''.join(_PAIR.pack(*p) for p in paid)
    evaluations = hashlib.sha256(trace).digest()
    canonical = json.dumps(info, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    choice = hashlib.sha256(canonical).digest()
    x, y = min(paid, key=lambda p: p[1])
    result = dict(x=x, fun=y, physical=len(paid), logical=len(paid), decision=info,
                  evaluations_sha256=evaluations.hex(), decision_sha256=choice.hex(),
                  trace_sha256=hashlib.sha256(b'spiral-opt/flank-reopen/run/v1\0' + evaluations + choice).hexdigest())
    if capture:
        result['observations'] = paid
    return result


# Exact source and selection provenance for the frozen numerical policy.


SOURCE_SHA256 = MappingProxyType({
    "experiments/affine_finish/solver.py": "1a5796aaf6e9f86bcbbea0c9ab25534eccd2253d10e73e8b9ad74d96f2c09f1a",
    "experiments/allocation_sweep/relief.py": "bc33a88a9a863db9b54d2deeeadb25d80bad072935bed1b17d1420cf3ba488ab",
    "experiments/allocation_sweep/solver.py": "92147cfeacc0ea32ca8a03051eab13e4b61b38b2ef156df13046ca2b1aab77e0",
    "experiments/bilateral_finish/geometry.py": "30554e2d59b65cc6f368c6a884cae32d1c426dd7beef4bdf4db5b8be710d757a",
    "experiments/bilateral_finish/lock.py": "a3678bcbe037a6c074d25ff74c519269f2f8b77335ea5dec4b25162c82b8be79",
    "experiments/flank_gate/solver.py": "8bc7ed8fda1e30c928d9e470b2ba7978e5c58e44c17b1bf90a3654831f378aed",
    "experiments/flank_height/__init__.py": "78ccc2ddeafa4b0e2678a5f5c40914bbc641bb9405a473c62b1629c59f3e7d56",
    "experiments/flank_height/solver.py": "d238c8739c14a67145b946c21da46aa073d0c9e124b607d4d42ab39b2b61c713",
    "experiments/flank_reopen/__init__.py": "cde5e4fdfd66b13b71a07360de9c627cfb2eec8f2b859c9d2edb1c6c52ba136d",
    "experiments/flank_reopen/design.py": "1d6ebc3f69b597a7d767e5ff2e6cf698bdeb14de23bd4677463bf1250b80f1de",
    "experiments/flank_reopen/results/adoption.json": "dcca541965baa5e2401aee3001eade97680003ddc28d3a42cac98dda1f32da0e",
    "experiments/flank_reopen/results/selection.json": "e2fb234cac583242be3209db8cf5b64cbbc1f412466ea5735e6eb88dbdb3a0f3",
    "experiments/gate_correction/__init__.py": "85be41e224f0a9c298ba6931d19d4561832e2137926a85f8daf2d635919bf1b5",
    "experiments/gate_correction/solver.py": "12f77b91ba2b013ef1b07b8a8c606c8929cc7f8cef39611688abd749340bf2c7",
    "experiments/gate_sweep/followup/__init__.py": "b253d17335c6602bf8be67f907e271c681a8c006200ef24ea7116843ce58705a",
    "experiments/gate_sweep/followup/policy.py": "3e6b53a4da731590604ebcf434fb183c61eb6d828d0d096db8e7277f38c9e953",
    "experiments/gate_sweep/solver.py": "bdad7724d6d68fd54a205ab38b00e19d5c5c17c8a4f2fe8ed7a5f06041b687d3",
    "experiments/inner_band/__init__.py": "f4f8124dcb711dbc69dec2ef5900f5266fec6e6081d2977a38fa090faf13ea0c",
    "experiments/inner_band/geometry.py": "f855e821ea1c35ea7673b5c310f7fd11b86572d48c19ff5a588b900e05e83772",
    "experiments/inner_band/lock.py": "edfa5cedd5c3819f9de1914810b04a97ee2763484d812971653f0f619db56c16",
    "experiments/local_ripple/__init__.py": "c0954a8ef6f122905914e212ad7bb4e3732d4fdac2781f1e6dbb8f3a26d52ac3",
    "experiments/local_ripple/geometry.py": "4e6db6cdac105cb085429bc3fa84d226103e19af36a8f0195f211a57a3c1f18e",
    "experiments/local_ripple/lock.py": "f243ec17ad6365de4e0c90cb7586f97fba57531015f28db5c5de7d41a4499838",
    "experiments/long_slope/fine.py": "07fa6fee1ac2b848106788bb1f778afa6964a9701419ce6f072d99df65edf389",
    "experiments/long_slope/geometry.py": "98d91f9c402767293ba66712a3fb991c90e536ef1ae9dd21c97415b9521e64a7",
    "experiments/long_slope/lock.py": "eff855dcac9c7f588762786ff06869a47480365aeb52d49d46a1ab762eb0f338",
    "experiments/phase_slope/__init__.py": "6ec024ba014d568024873dd824da9960d9d1952f1711c589626927611feb4a6b",
    "experiments/phase_slope/design.py": "4927d37371fad1ddca58237a4d4d48b16f085baa3e3e6b4affbd3a7efb7757cb",
    "experiments/plateau_finish/geometry.py": "7be29b1e391dcc0d5d85eec20130ae542bb74d188b6fffe9744ff1413188389b",
    "experiments/plateau_finish/lock.py": "ce587d1524967b5e113965525246c2dd96211d994ff95120045ae3edf41139f7",
    "experiments/short_flank/__init__.py": "f49c61f2fdb3016af2a200d90a9c9c9d473279e1c3643bda1b9ba78e1107ec58",
    "experiments/short_flank/geometry.py": "4382f039dca12cff523e715cc0b1f45e83541ed28e684cde8541efe5c0fe36af",
    "experiments/short_flank/lock.py": "f05a6f7b652db8a4ba22d3cac169cb6770156312526f72889c3ebb934926884b",
    "experiments/terminal_sweep/solver.py": "08349b5cd14b67b1834c19ee76fd645f8c0f93c3b61b1be35d88965f332a6cf1",
    "experiments/three_valleys/__init__.py": "933f74784baf3b7c2b2562f557e9338c633fd2982109923f43408df769414cd5",
    "experiments/valley_scale/design.py": "585e37254a8fb1a4121b9a80cfb3ecea2e8f2b1d6ab5acf05f75f6a75026439c",
    "experiments/valley_scale/results/selection.json": "a0b4821f7c3bfa988f2e7e97f82e7f99b6b806b68227305d9273553eaaa5c72b",
    "experiments/valley_scale/results/shoulder-selection.json": "fcb2489c239e332afdaa0758dcda6ebe1ce5e9f29211fa07fcd4d57104f05f2b",
    "experiments/valley_scale/rules.py": "e461f3bf9b2b5a9796d3a3b9e5e532feba96bb0a908a10b52902ce28f7c4b0bc",
    "experiments/valley_scale/shoulder.py": "93bbafa93520721e5f28d4b4e5c79d833298f81d0c3c268b06e498da92a7a3d5",
    "experiments/veto_finish/geometry.py": "35e828961ebd8b9a97be752c3d39b793b271c00ed064d6ad1fe92f04d0d1782e",
    "experiments/veto_finish/lock.py": "ba0fc40e1f22e5eef4bf259f33ae20a9703b6a3200256fffd8ec77c1f77bb730",
    "spiral_refine.py": "4845aef27c8226b566d31a98850d53643dfae37f64a957364d743743bd3687df"
})
