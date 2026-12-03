"""Deterministic scouting pilot using the frozen p12-interleave local rule."""
import hashlib
import heapq
import math
import struct

from spiral_refine import _minima, _vertex
from spiral_refine_schedule import _refine


ARMS = ("uniform", "coverage", "adaptive")
TRACE_HEADER = b"spiral-opt/adaptive-scout/trace/v1\0"
# Each event has a one-byte tag and a fixed network-order binary payload.
# Evaluations end with the paid x and f(x). Integers are counts/indices.
_LAYOUTS = (
    ("start_uniform", "ddQ"), ("start_coverage", "ddQ"), ("start_adaptive", "ddQ"),
    ("uniform_grid", "dd"), ("coarse_grid", "dd"),
    ("widest", "dddd"), ("promising", "dddd"), ("fallback_widest", "dddd"),
    ("scout_exhausted", "Q"), ("scout_end", "Qdd"),
    ("initial_minimum", "Q"), ("infill", "dddd"), ("infill_skip", "ddd"),
    ("infill_end", "Qdd"), ("bracket", "Qdddddd"),
    ("local_parabolic", "dd"), ("local_anchor_guard", "dd"),
    ("local_anchor_interleave", "dd"), ("local_end", "QQQ"),
    ("finish", "Qdd"),
)
_ENCODERS = {label: (bytes([index]), struct.Struct(">" + fmt))
             for index, (label, fmt) in enumerate(_LAYOUTS)}
_PAIR = struct.Struct(">dd")


def trace_digest(events):
    """Rebuild trace_sha256 from a captured trace, including a JSON round trip."""
    digest = hashlib.sha256(TRACE_HEADER)
    for label, *args in events:
        tag, encoder = _ENCODERS[label]
        digest.update(tag + encoder.pack(*args))
    return digest.hexdigest()


class _Audit:
    def __init__(self, objective, arm, lo, hi, budget, capture):
        self.objective = objective
        self.lo, self.hi, self.budget = lo, hi, budget
        self.best, self.x, self.calls = math.inf, None, 0
        self.events = [] if capture else None
        self.trace = hashlib.sha256(TRACE_HEADER)
        self.evaluations = hashlib.sha256()
        self.note("start_" + arm, lo, hi, budget)

    def note(self, label, *args):
        tag, encoder = _ENCODERS[label]
        self.trace.update(tag + encoder.pack(*args))
        if self.events is not None:
            self.events.append((label, *args))

    def evaluate(self, label, x, *context):
        if not self.lo <= x <= self.hi or self.calls >= self.budget:
            raise RuntimeError("out-of-bounds or over-budget objective request")
        self.calls += 1
        y = float(self.objective(x))
        if not math.isfinite(y):
            raise ValueError("objective must return a finite scalar")
        self.evaluations.update(_PAIR.pack(x, y))
        self.note(label, *context, x, y)
        if y < self.best:
            self.best, self.x = y, x
        return y


class _Intervals:
    """Live gaps, ordered by width and, when allowed, promising endpoint value."""
    def __init__(self, minimum_child):
        self.minimum_child = minimum_child
        self.by_width = []
        self.by_value = []
        self.live = set()

    def add(self, a, b, fa, fb):
        width = b-a
        midpoint = a + width*0.5
        if not a < midpoint < b:
            return
        self.live.add((a, b))
        heapq.heappush(self.by_width, (-width, a, b))
        if min(midpoint-a, b-midpoint) >= self.minimum_child:
            heapq.heappush(self.by_value, (min(fa, fb), -width, a, b))

    def pop(self, promising):
        for label, queue in ([("promising", self.by_value), ("fallback_widest", self.by_width)]
                             if promising else [("widest", self.by_width)]):
            while queue:
                a, b = heapq.heappop(queue)[-2:]
                if (a, b) in self.live:
                    self.live.remove((a, b))
                    return label, a, b
        return None


def _sample(arm, audit, target):
    lo, hi = audit.lo, audit.hi
    span = hi-lo
    uniform = arm == "uniform"
    count = target if uniform else max(2, target//2)
    label = "uniform_grid" if uniform else "coarse_grid"
    samples = []
    for i in range(count):
        x = hi if i == count-1 else min(hi, lo + span*(i/(count-1)))
        samples.append((x, audit.evaluate(label, x)))
    if uniform:
        return samples

    intervals = _Intervals((span/(target-1))*0.5)
    values = dict(samples)
    for (a, fa), (b, fb) in zip(samples, samples[1:]):
        intervals.add(a, b, fa, fb)
    for i in range(target-count):
        choice = intervals.pop(arm == "adaptive" and i % 2 == 1)
        if choice is None:
            audit.note("scout_exhausted", audit.calls)
            break
        label, a, b = choice
        x = a + (b-a)*0.5
        y = audit.evaluate(label, x, a, b)
        samples.append((x, y))
        values[x] = y
        intervals.add(a, x, values[a], y)
        intervals.add(x, b, y, values[b])
    return sorted(samples, key=lambda s: s[0])


def _audited_refine(audit, points, values, index, known):
    left, right = max(0, index-1), min(index+1, len(points)-1)
    a, b, c = points[left], points[index], points[right]
    fa, fb, fc = values[left], values[index], values[right]
    audit.note("bracket", index, a, b, c, fa, fb, fc)
    previous_parabolic = False
    paid_count = 0

    def observe(x):
        # Observe the frozen kernel's proposal, independently checking the
        # numerical guard and maintaining the three-point state for audit.
        nonlocal a, b, c, fa, fb, fc, previous_parabolic, paid_count
        if previous_parabolic:
            label = "local_anchor_interleave"
        else:
            vertex = _vertex(a, b, c, fa, fb, fc, known)
            label = "local_parabolic" if vertex is not None else "local_anchor_guard"
            if vertex is not None and x != vertex:
                raise RuntimeError("local interpolation replay mismatch")
        previous_parabolic = label == "local_parabolic"
        paid_count += previous_parabolic
        fx = audit.evaluate(label, x)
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
        return fx

    before = audit.calls
    paid, improved = _refine(observe, a, b, c, fa, fb, fc, known, 12, "interleave")
    if paid != paid_count:
        raise RuntimeError("local interpolation count mismatch")
    audit.note("local_end", audit.calls-before, paid, improved)
    return audit.calls > before, paid, improved


def _max_gap(points):
    return max(b-a for a, b in zip(points, points[1:]))


def run_scout(arm, fun, bounds, budget, *, capture=False):
    """Scout with one of three designs, then run incumbent-preserving refinement.

    The uniform arm follows run_schedule("p12-interleave", ...) including all
    first-on-tie behavior. The other arms first spend floor((budget-48)/2)
    scout calls (at least two) on an endpoint-inclusive coarse grid. They
    bisect the widest representable interval, breaking ties leftward. Adaptive
    alternates widest (first) with the interval having the lowest observed
    endpoint value, breaking ties by width then left coordinate. Both children
    of a promising split must span at least half the nominal final grid
    spacing. If none qualify, it falls back to widest. Unsplittable intervals
    leave the queue. All scout observations are sorted before incumbent ranking.

    capture=True includes ordered trace events. evaluations_sha256 covers
    concatenated big-endian binary64 (x, f(x)) pairs, without a prefix.
    trace_sha256 also covers the arm, bounds, budget, chosen intervals,
    candidates, phase cutoffs and each local proposal type using _LAYOUTS.
    Reuse trace_digest to verify a stored trace. No objective call is cached.
    """
    if arm not in ARMS:
        raise ValueError(f"unrecognized arm {arm!r}")
    if type(budget) is not int or budget < 50:
        raise ValueError("budget must leave at least two scout evaluations after reserving 48")
    lo, hi = map(float, bounds)
    if not math.isfinite(hi-lo) or not lo < hi:
        raise ValueError("finite ordered bounds with finite width required")

    audit = _Audit(fun, arm, lo, hi, budget, capture)
    samples = _sample(arm, audit, budget-48)
    points, values = zip(*samples)
    scout_calls, scout_best, scout_x = audit.calls, audit.best, audit.x
    scout_gap = _max_gap(points)
    audit.note("scout_end", scout_calls, scout_x, scout_best)
    selected = _minima(values)[:4]
    initial = len(selected)
    for idx in selected:
        audit.note("initial_minimum", idx)
    known = set(points)
    slots = (4-initial)*12
    additions = []
    for j in range(slots):
        i = (2*j+1)*(len(points)-1)//(2*slots)
        a, b = points[i], points[i+1]
        x = a + (b-a)*0.5
        if a < x < b and x not in known:
            additions.append((x, audit.evaluate("infill", x, a, b)))
            known.add(x)
        else:
            audit.note("infill_skip", a, b, x)
    if additions:
        samples = sorted(samples + additions, key=lambda s: s[0])
        points, values = zip(*samples)
        selected = _minima(values)[:initial]
    infill_best, infill_x = audit.best, audit.x
    audit.note("infill_end", len(additions), infill_x, infill_best)

    refined = parabolic = improved = 0
    for index in selected:
        did_refine, used, better = _audited_refine(audit, points, values, index, known)
        refined += did_refine
        parabolic += used
        improved += better
    local = audit.calls - scout_calls - len(additions)
    audit.note("finish", audit.calls, audit.x, audit.best)
    result = dict(x=audit.x, fun=audit.best, physical=audit.calls, logical=audit.calls,
                  cache_hits=0, scout_calls=scout_calls, scout_best=scout_best, scout_x=scout_x,
                  infill_calls=len(additions), infill_x=infill_x, infill_best=infill_best,
                  refinement_calls=local, initial_brackets=initial, refined_brackets=refined,
                  parabolic_calls=parabolic, parabolic_improvements=improved,
                  anchor_calls=local-parabolic, max_scout_gap=scout_gap,
                  max_infill_gap=_max_gap(points), trace_sha256=audit.trace.hexdigest(),
                  evaluations_sha256=audit.evaluations.hexdigest())
    if capture:
        result["trace"] = audit.events
    return result
