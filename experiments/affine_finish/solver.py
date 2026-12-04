"""An observation-only alternative to the final request of the locked B−4 gate."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import struct

from experiments import gate_correction as parent
from experiments.gate_correction import solver as parent_solver

PAIR = struct.Struct(">dd")
MODELS = ("symmetric", "lines", "blend")
FRACTIONS = (.5, .75, 1.)
ACTIONS = tuple((model, fraction) for model in MODELS for fraction in FRACTIONS)
PARENT = "00-keep"


@dataclass(frozen=True)
class Rule:
    action: int
    flanks: str
    threshold: float
    radius: float | None


def rule_grid():
    rules = {PARENT: Rule(-1, "none", 0., None)}
    guards = [("none", 0.)]
    guards += [(k, t) for k in ("one", "both") for t in (.5, .75, .9, .97, .99, .999, 1.-2.**-20)]
    for action, (model, fraction) in enumerate(ACTIONS):
        for flanks, threshold in guards:
            for radius in (None, 1., .25, .0625, .015625):
                cap = "any" if radius is None else str(radius)
                name = f"{model}-f{fraction:g}-{flanks}{threshold:.12g}-r{cap}"
                rules[name] = Rule(action, flanks, threshold, radius)
    return rules


RULES = rule_grid()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Valley:
    left: float
    bottom: float
    right: float
    symmetric: float | None
    lines: float | None
    one: float
    both: float
    radius: float


def slope_agreement(h1, w1, h2, w2):
    if min(h1, h2, w1, w2) <= 0.:
        return 0.
    length = max(w1, w2)
    p, q = h1*(w2/length), h2*(w1/length)
    return min(p, q)/max(p, q) if max(p, q) else 0.


def valley(points, bounds, budget):
    """Fit a strict interior minimum using distinct sorted paid positions."""
    xs = sorted(points)
    if len(xs) < 3:
        return None
    b = min(xs, key=points.__getitem__)
    i = xs.index(b)
    if i == 0 or i+1 == len(xs):
        return None
    l, r = xs[i-1], xs[i+1]
    y = points[b]
    if min(points[l], points[r]) <= y:
        return None
    high = max(points.values())
    mult = 1. if math.isfinite(high-y) else .5
    span = high*mult-y*mult
    def height(x):
        return (points[x]*mult-y*mult)/span

    dl, dr, w = b-l, r-b, r-l
    hl, hr = height(l), height(r)
    left_slope, right_slope = hl*(dr/w), hr*(dl/w)
    sym = None
    if max(left_slope, right_slope) > 0.:
        if left_slope >= right_slope:
            sym = b+.5*dr*(1.-right_slope/left_slope)
        else:
            sym = b-.5*dl*(1.-left_slope/right_slope)

    left = right = 0.
    line_l = line_r = None
    if i >= 2:
        outer = xs[i-2]
        rise, width = height(outer)-hl, l-outer
        left = slope_agreement(hl, dl, rise, width)
        if rise > 0.:
            line_l = rise*(w/width)
    if i+2 < len(xs):
        outer = xs[i+2]
        rise, width = height(outer)-hr, outer-r
        right = slope_agreement(hr, dr, rise, width)
        if rise > 0.:
            line_r = rise*(w/width)
    cross = None
    if line_l is not None and line_r is not None and math.isfinite(line_l+line_r) and line_l+line_r > 0.:
        u = (hl-hr+line_r)/(line_l+line_r)
        if 0. < u < 1.:
            cross = l+u*w
    radius = (max(dl, dr)/(bounds[1]-bounds[0]))*(budget-49)
    return Valley(l, b, r, sym, cross, max(left, right), min(left, right), radius)


def coordinates(shape, points, native):
    """Return one valid scalar per action. Unavailable or already-paid points use the parent's offer."""
    if shape is None:
        return (native,)*len(ACTIONS)
    v, f = shape.symmetric, shape.lines
    blend = v+.5*(f-v) if v is not None and f is not None else None
    proposals = []
    for target in (v, f, blend):
        for fraction in FRACTIONS:
            x = None if target is None else target if fraction == 1. else shape.bottom+(target-shape.bottom)*fraction
            proposals.append(x if x is not None and shape.left < x < shape.right and x not in points else native)
    return tuple(proposals)


def choose(rule, shape, proposals, native):
    if rule.action < 0 or shape is None:
        return native
    if rule.radius is not None and shape.radius > rule.radius:
        return native
    if rule.flanks != "none" and getattr(shape, rule.flanks) < rule.threshold:
        return native
    return proposals[rule.action]


class _LastOffer(Exception):
    """Suspend the native solver before its final call reaches the external objective."""


def run_rule(name, fun, bounds, budget, capture=False):
    rule = RULES[name]
    bounds = tuple(map(float, bounds))
    paid = []
    def pay(x):
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("objective must return a finite scalar")
        paid.append((x, y))
        return y
    def ask(x):
        if len(paid) == budget-1:
            raise _LastOffer(x)
        return pay(x)

    native = picked = shape = None
    try:
        parent.run_locked(ask, bounds, budget)
    except _LastOffer as offer:
        native = offer.args[0]
    prefix = b"".join(PAIR.pack(*p) for p in paid)
    if native is not None:
        points = dict(paid)
        shape = valley(points, bounds, budget)
        picked = choose(rule, shape, coordinates(shape, points, native), native)
        pay(picked)
    end = budget-4
    cutoff, upstream = 0, None
    if len(paid) >= end:
        features = parent_solver.features(paid[:end], bounds)
        cutoff = parent_solver.choose_cutoff(parent.LOCKED_RULE, features)
        kernel = parent_solver.kernel(parent.LOCKED_RULE)
        upstream = kernel.decision_digest(parent.LOCKED_RULE, sha(prefix[:end*PAIR.size]), features, cutoff)
    decision = dict(policy=name, parent=parent.LOCKED_RULE, bounds=bounds, budget=budget, cutoff=cutoff,
                    parent_decision_sha256=upstream, prefix_sha256=sha(prefix), native=native, picked=picked,
                    valley=None if shape is None else asdict(shape))
    decision_hash = sha(b"spiral-opt/affine-finish/choice/v1\0"+canonical(decision))
    raw = prefix if native is None else prefix+PAIR.pack(*paid[-1])
    evaluations = sha(raw)
    trace = sha(b"spiral-opt/affine-finish/run/v1\0"+bytes.fromhex(evaluations)+bytes.fromhex(decision_hash))
    best = min(paid, key=lambda item: item[1])
    result = dict(x=best[0], fun=best[1], physical=len(paid), logical=len(paid), cache_hits=0,
                  chosen_cutoff=cutoff, replaced=native != picked, decision=decision, decision_sha256=decision_hash,
                  evaluations_sha256=evaluations, trace_sha256=trace)
    if capture:
        result["observations"] = paid
    return result
