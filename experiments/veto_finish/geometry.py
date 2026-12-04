"""Scale-free evidence available before either final candidate is evaluated."""
from itertools import product
import math

METRICS = ("toward_linearity", "away_linearity", "inner_balance",
           "separation", "quadratic_preference", "parent_offset")
LEVELS = (0., 1/32, 1/16, 1/8, 1/4, 3/8, 1/2, 5/8, 3/4, 7/8, 15/16, 31/32, 1.)


def rules():
    atoms = [[(metric, op, level) for op in ("le", "ge") for level in LEVELS] for metric in METRICS]
    yield ()
    for group in atoms:
        for atom in group:
            yield (atom,)
    for flank, position in product(atoms[:3], atoms[3:]):
        yield from product(flank, position)


def label(terms):
    return "__".join(f"{metric}-{op}-{value:g}" for metric, op, value in terms) or "keep-curvature"


def accepts(terms, values):
    if not terms:
        return False
    for metric, op, level in terms:
        x = values[METRICS.index(metric)]
        if not (x <= level if op == "le" else x >= level):
            return False
    return True


def features(points, native, v):
    """Called only for a guarded, distinct V offer with a strict paid interior minimum."""
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    left, bottom, right = xs[i-1:i+2]
    width = right-left
    lo, hi = points[bottom], max(points.values())
    factor = 1. if math.isfinite(hi-lo) else .5
    span = hi*factor-lo*factor

    def height(j):
        return (points[xs[j]]*factor-lo*factor)/span

    def linearity(side):
        j, k = i+side, i+2*side
        if k < 0 or k >= len(xs):
            return 0.
        rise = height(k)-height(j)
        if rise <= 0.:
            return 0.
        a, b = abs(xs[j]-bottom), abs(xs[k]-xs[j])
        scale = max(a,b)
        inner, outer = height(j)*(b/scale), rise*(a/scale)
        return min(inner,outer)/max(inner,outer) if max(inner,outer) else 0.

    u = (bottom-left)/width
    w = (right-bottom)/width
    sl, sr = height(i-1)*w, height(i+1)*u
    total = sl+sr
    q = u + .5*(w*(sl/total)-u*(sr/total)) if total else u
    # Bound the influence of a parent offer from a different bracket.
    p = max(-1., min(2., (native-left)/width))
    z = (v-left)/width
    dv, dp = abs(z-q), abs(p-q)
    toward = 1 if v > bottom else -1
    return (linearity(toward), linearity(-toward), min(sl,sr)/max(sl,sr) if max(sl,sr) else 0.,
            min(1.,abs(p-z)), dv/(dv+dp) if dv+dp else .5, min(1.,abs(p-u)))
