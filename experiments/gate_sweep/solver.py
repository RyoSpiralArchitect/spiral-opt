"""Route a single four-call decision using only the ordered, paid observations."""
from bisect import bisect_left, bisect_right
import hashlib
import math
from struct import Struct

from experiments.terminal_sweep import solver as terminal
from spiral_refine import _vertex


_PAIR = Struct(">dd")
_FLOAT = Struct(">d")
FEATURE_NAMES = (
    "shoulder", "outer", "isolation", "median_depth", "resolution", "balance",
    "gain4", "gain12", "gain24", "gain_share4", "vertex_gain",
)


def features(paid_prefix, bounds):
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
        raise ValueError("a B-4 gate prefix must contain the scout and 44 further calls")
    lo, hi = bounds
    if not lo < hi or not math.isfinite(hi-lo):
        raise ValueError("finite ordered bounds with finite span required")
    values = dict(paid_prefix)
    xs = sorted(values)
    ys = [values[x] for x in xs]
    low, high = min(ys), max(ys)
    if low == high:
        return dict.fromkeys(FEATURE_NAMES, 0.0)
    # Halving avoids overflow for observed ranges spanning both finite extremes.
    scale = 1.0 if math.isfinite(high-low) else 0.5
    denom = high*scale-low*scale

    def depth(y):
        return (y*scale-low*scale)/denom

    # Use the same plateau midpoint and leftmost-lowest tie policy as the
    # reopened valley pool, including when several disjoint wells are tied.
    i = ys.index(low)
    j = i
    while j+1 < len(ys) and ys[j+1] == low:
        j += 1
    i = (i+j)//2
    x = xs[i]
    left, right = max(0,i-1), min(len(xs)-1,i+1)
    dl, dr = depth(ys[left]), depth(ys[right])
    shoulder = max(dl,dr)
    span = hi-lo
    grid = span/(n_scout-1)
    outer_left = bisect_right(xs, x-grid, 0, i)-1
    outer_right = bisect_left(xs, x+grid, i+1)
    sides, distant = [], []
    if outer_left >= 0:
        sides.append(ys[outer_left])
        distant.append(min(ys[:outer_left+1]))
    if outer_right < len(xs):
        sides.append(ys[outer_right])
        distant.append(min(ys[outer_right:]))
    # Near the midpoint with a two-coordinate scout, both sides can fall inside
    # one original scout spacing. In that case no outside depth is observed.
    outer = depth(min(sides)) if sides else 0.0
    isolation = depth(min(distant)) if distant else 0.0
    ranked = sorted(ys)
    mid = len(ys)//2
    median_depth = (depth(ranked[(len(ys)-1)//2]) + depth(ranked[mid]))*0.5
    result = dict(shoulder=shoulder, outer=outer, isolation=isolation,
                  median_depth=median_depth, resolution=(max(x-xs[left],xs[right]-x)/span)*(n_scout-1),
                  balance=min(dl,dr)/shoulder if shoulder else 0.0)
    # Trace order matters here: the comparison is the incumbent just before
    # the trailing k evaluations, not the value of the kth last callback.
    for k in (4,12,24):
        result[f"gain{k}"] = depth(min(y for _,y in paid_prefix[:-k]))
    result["gain_share4"] = result["gain4"]/result["gain24"] if result["gain24"] else 0.0
    # Estimate the reduction at the actual guarded quadratic proposal, using
    # the interpolating polynomial through the three paid adjacent samples.
    result["vertex_gain"] = 0.0
    a, c = xs[left], xs[right]
    proposed = _vertex(a,x,c,ys[left],ys[i],ys[right],values)
    if proposed is not None:
        width = c-a
        u, v, f = (a-x)/width, (c-x)/width, (proposed-x)/width
        # The parabola centered at its vertex gives depth(z) = A*z*(z-2*f).
        # Use the more separated endpoint to avoid near-zero divisors.
        divisor, rise = max(((u*(u-2*f),dl),(v*(v-2*f),dr)),key=lambda r:r[0])
        if divisor > 0:
            result["vertex_gain"] = min(1.0,rise*(f*f)/divisor)
    return result


def _rules():
    rules = {}

    def add(*clauses):
        name = "--".join(f"{key}-{op}-{format(t, '.12g')}" for key,op,t in clauses)
        rules[name] = clauses

    for key,cutpoints in (
        ("shoulder", (2**-24,2**-16,2**-12,2**-8,2**-4,0.25)),
        ("outer", (1/64,1/16,0.25,0.5,0.75)),
        ("isolation", (1/64,1/16,0.25,0.5)),
        ("median_depth", (0.25,0.5,0.75)),
        ("balance", (1/16,0.25,0.5)),
        ("resolution", (1/64,1/8,0.5)),
        ("gain_share4", (0.25,0.5,0.875)),
        ("vertex_gain", (2**-16,2**-10,1/64,1/8)),
    ):
        for t in cutpoints:
            add((key,"ge",t))
    for w in (4,12,24):
        gain = f"gain{w}"
        for t in (0.0,2**-16,2**-10,1/64,1/8,0.25):
            add((gain,"gt",t))
        for d in (1/16,0.25,0.5):
            for t in (0.0,2**-12):
                for op in ("gt","le"):
                    add(("outer","ge",d),(gain,op,t))
            add(("isolation","ge",d),(gain,"gt",0.0))
    for d in (1/16,0.25,0.5):
        for r in (1/64,1/8,0.5):
            add(("outer","ge",d),("resolution","ge",r))
            add(("isolation","ge",d),("resolution","ge",r))
        for t in (2**-16,2**-10,1/64):
            add(("outer","ge",d),("shoulder","ge",t))
            add(("outer","ge",d),("shoulder","lt",t))
        for b in (1/16,0.5):
            add(("outer","ge",d),("balance","ge",b))
    for depth_key in ("shoulder","isolation","vertex_gain"):
        for depth_threshold in (1/64,1/8,0.5):
            for signal,t in (("gain4",1/64),("gain12",1/64),("gain_share4",0.875)):
                add((depth_key,"ge",depth_threshold),(signal,"ge",t))
    for lo,hi in ((2**-16,2**-8),(2**-12,1/16),(2**-8,0.25)):
        add(("shoulder","ge",lo),("shoulder","lt",hi))
    return rules


RULES = _rules()


def choose_cutoff(rule_id, measured):
    """Start now (4) iff every registered inequality holds, otherwise wait (2)."""
    try:
        clauses = RULES[rule_id]
    except KeyError:
        raise ValueError(f"unknown gate rule {rule_id!r}") from None
    for key,op,threshold in clauses:
        x = measured[key]
        if ((op == "ge" and x < threshold) or (op == "gt" and x <= threshold)
                or (op == "le" and x > threshold) or (op == "lt" and x >= threshold)):
            return 2
    return 4


def decision_digest(rule_id, prefix_sha256, measured, cutoff):
    """Commit the rule, complete B−4 observations, numeric signals and selected route."""
    h = hashlib.sha256(b"spiral-opt/gate-sweep/decision/v1\0" + rule_id.encode("ascii") + b"\0")
    h.update(bytes.fromhex(prefix_sha256))
    h.update(bytes([cutoff]))
    if measured is not None:
        for key in FEATURE_NAMES:
            h.update(key.encode("ascii") + b"\0" + _FLOAT.pack(measured[key]))
    return h.hexdigest()


def trace_digest(decision_sha256, branch_trace_sha256):
    return hashlib.sha256(b"spiral-opt/gate-sweep/trace/v1\0" + bytes.fromhex(decision_sha256)
                          + bytes.fromhex(branch_trace_sha256)).hexdigest()


class _StartAtFour(Exception):
    pass


def run_rule(rule_id, fun, bounds, budget, capture=False):
    """Call the objective once per paid point, with one irrevocable decision at B−4.

    For a four-call route, restore the frozen four-call solver's state by
    replaying the already paid prefix in memory, checking every requested
    coordinate. Only new evaluations reach the caller's objective.
    """
    if rule_id not in RULES:
        raise ValueError(f"unknown gate rule {rule_id!r}")
    bounds = tuple(map(float,bounds))
    paid = []
    prefix_hash = hashlib.sha256()
    measured = None
    cutoff = 0

    def before_switch(x):
        nonlocal measured, cutoff
        y = float(fun(x))
        if len(paid) < budget-4:
            paid.append((x,y))
            prefix_hash.update(_PAIR.pack(x,y))
            if len(paid) == budget-4:
                if not math.isfinite(y):
                    raise ValueError("objective must return a finite scalar")
                measured = features(paid, bounds)
                cutoff = choose_cutoff(rule_id, measured)
                if cutoff == 4:
                    raise _StartAtFour
        return y

    replayed = 0
    try:
        result = terminal.run_rule("t2-vertex",before_switch,bounds,budget,capture=capture)
    except _StartAtFour:
        def restore_or_pay(x):
            nonlocal replayed
            if replayed < len(paid):
                expected,y = paid[replayed]
                if _FLOAT.pack(x) != _FLOAT.pack(expected):
                    raise RuntimeError("fixed four-call prefix requested a different coordinate")
                replayed += 1
                return y
            return fun(x)

        result = terminal.run_rule("t4-vertex",restore_or_pay,bounds,budget,capture=capture)
        if replayed != len(paid):
            raise RuntimeError("fixed four-call prefix ended during restoration")

    prefix = prefix_hash.hexdigest()
    gate_hash = decision_digest(rule_id,prefix,measured,cutoff)
    branch_hash = result["trace_sha256"]
    result.update(chosen_cutoff=cutoff, features=measured, gate_prefix_sha256=prefix,
                  decision_sha256=gate_hash, branch_trace_sha256=branch_hash,
                  trace_sha256=trace_digest(gate_hash,branch_hash), replayed_prefix_calls=replayed)
    return result
