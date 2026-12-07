"""Phase-shifted scout and a raw-coordinate rule for the 256th observation."""
from functools import lru_cache
from hashlib import sha256
import math
from types import FunctionType, SimpleNamespace
from experiments import gate_correction, inner_band, local_ripple, plateau_finish
from experiments.affine_finish import solver as finish
from experiments.allocation_sweep import relief
from experiments.gate_correction import solver as gate
from experiments.long_slope import geometry, lock
from experiments.phase_slope.design import BUDGET, PHASE_TICKS, RAW_HIGH, RAW_LOW, accepts_raw

MODES = ("native", "v", "exterior", "fine", "raw")

@lru_cache(maxsize=32)
def grid(lo, hi, n, tick):
    if tick == 0:
        return relief._spread_grid(lo, hi, n)
    span = hi-lo
    xs = (lo, *(lo+span*((i+tick/4)/(n-1)) for i in range(1,n-1)), hi)
    distinct = tuple(dict.fromkeys(xs))
    m = len(distinct)-1
    target = m*(math.sqrt(5)-1)*.5
    stride = min((k for k in range(1,m) if math.gcd(k,m)==1),
                 key=lambda k:(abs(k-target),k), default=1)
    ranks = [0]*m
    for k in range(m):
        ranks[(m//2+k*stride)%m] = k
    gaps = tuple((-round((b-a)/span*(n-1)*1_000_000), rank, a, b)
                 for a,b,rank in zip(distinct,distinct[1:],ranks) if a<a+(b-a)*.5<b)
    return xs,distinct,tuple(ranks),gaps

def scoped(function, **overrides):
    return FunctionType(function.__code__,function.__globals__ | overrides,
                        function.__name__,function.__defaults__,function.__closure__)

@lru_cache(maxsize=len(PHASE_TICKS))
def phase_native(tick):
    base = gate.kernel(gate_correction.LOCKED_RULE)
    if tick == 0:
        return base.run_rule
    samples = SimpleNamespace(**(vars(relief) | {"_spread_grid":lambda lo,hi,n:grid(lo,hi,n,tick)}))
    terminal = scoped(base.terminal.run_rule, relief=samples)
    return scoped(base.run_rule,terminal=SimpleNamespace(run_rule=terminal))

def describe(points, bounds, native):
    shape = local_ripple.valley(points,bounds,BUDGET)
    offers = finish.coordinates(shape,points,native)
    vertex = offers[finish.ACTIONS.index(("symmetric",1.))]
    curvature = bool(shape and shape.use_v)
    veto = bilateral = False
    parent = curvature
    interval = None
    if shape and shape.local_atom_mask and vertex != native:
        previous = plateau_finish.bilateral
        veto = previous.veto_geometry.accepts(previous.veto_lock.TERMS,
                    previous.veto_geometry.features(points,native,vertex))
        if veto:
            bilateral = previous.geometry.retains(previous.lock.RULE,previous.geometry.evidence(points,vertex))
            if not bilateral:
                band = inner_band.BandDecision("exterior_window",BUDGET)
                parent = band.accepts(plateau_finish.lock.RULE,band.features(points,vertex))
                if not parent:
                    interval = geometry.observed(points,vertex,band.profile)
    measured = None
    if interval is not None:
        normalized,x0,y0,x1,y1 = interval
        xs = sorted(points)
        i = xs.index(shape.bottom)
        l,b,h = xs[i-1:i+2]
        inner = max((points[l]-points[b])/(b-l),(points[h]-points[b])/(h-b))
        if inner > 0:
            raw = (y1-y0)/abs(x1-x0)/inner
            if math.isfinite(raw):
                measured = (normalized,raw,l,points[l],b,points[b],h,points[h],x0,y0,x1,y1)
    fine = interval is not None and lock.RULES["fine"].accepts(interval[0])
    raw = measured is not None and accepts_raw(measured[1])
    return dict(native=native,vertex=vertex,curvature=curvature,veto=veto,bilateral=bilateral,
                exterior=parent,eligible=interval is not None,fine_add=fine,raw_add=raw,geometry=measured)

def run(mode, fun, bounds, budget=BUDGET, phase=0., capture=False):
    if mode not in MODES or type(budget) is not int or budget != BUDGET or phase*4 not in PHASE_TICKS:
        raise ValueError("expected a registered mode, phase and 256 evaluations")
    tick = int(phase*4)
    bounds = tuple(map(float,bounds))
    paid = []
    def pay(x):
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("finite observation required")
        paid.append((x,y))
        return y
    def ask(x):
        if len(paid)==BUDGET-1:
            raise finish._LastOffer(x)
        return pay(x)
    decision = dict(phase=tick/4, mode=mode, budget=budget, bounds=bounds,
                    previous_selection_sha256=lock.DIGEST,
                    raw_window_inclusive=(RAW_LOW.hex(), RAW_HIGH.hex()), offer=None)
    try:
        phase_native(tick)(gate_correction.LOCKED_RULE,ask,bounds,budget)
    except finish._LastOffer as last:
        d = describe(dict(paid),bounds,last.args[0])
        use_v = mode=="v" or (mode in ("exterior","fine","raw") and d["exterior"]) or (
            mode=="fine" and d["fine_add"]) or (mode=="raw" and d["raw_add"])
        decision["offer"] = d
        pay(d["vertex"] if use_v else d["native"])
    observations = b"".join(finish.PAIR.pack(*p) for p in paid)
    evaluation = sha256(observations).digest()
    choice = sha256(b"spiral-opt/phase-slope/choice/v1\0"+finish.canonical(decision)).digest()
    trace = sha256(b"spiral-opt/phase-slope/run/v1\0"+evaluation+choice).hexdigest()
    x,y = min(paid,key=lambda p:p[1])
    result = dict(x=x,fun=y,physical=len(paid),logical=len(paid),decision=decision,
                  evaluations_sha256=evaluation.hex(),decision_sha256=choice.hex(),trace_sha256=trace)
    if capture:
        result["observations"] = paid
    return result
