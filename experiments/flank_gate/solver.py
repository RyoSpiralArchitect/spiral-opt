"""Choose once between the native last proposal and the already published symmetric V."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from types import FunctionType

from experiments.affine_finish import solver as finish


@dataclass(frozen=True)
class Evidence(finish.Valley):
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


GEOMETRY = ("same","across","support","pair","distant","anywhere","chain","exterior",
            "inner","spacing","apex","outer_strength","one","both","radius")


def compare(first, second):
    """Return slope agreement and the second slope's share of their sum."""
    a, w = first
    b, v = second
    if min(a,b,w,v) <= 0.:
        return 0., 0.
    height, width = max(a,b), max(w,v)
    p, q = (a/height)*(v/width), (b/height)*(w/width)
    return (min(p,q)/max(p,q), q/(p+q)) if max(p,q) else (0.,0.)


def valley(points, bounds, budget):
    base = finish.valley(points,bounds,budget)
    if base is None:
        return None
    xs = sorted(points)
    i = xs.index(base.bottom)
    low, high = points[base.bottom], max(points.values())
    mult = .5 if high-low == float("inf") else 1.
    scale = high*mult-low*mult
    def height(j):
        return (points[xs[j]]*mult-low*mult)/scale
    def segment(side, distance):
        a, b = i+side*distance, i+side*(distance+1)
        if not 0 <= b < len(xs):
            return 0., 1.
        return height(b)-height(a), abs(xs[b]-xs[a])

    left, right = segment(-1,0), segment(1,0)
    l, b, r = base.left, base.bottom, base.right
    w = r-l
    steep_left = left[0]*((r-b)/w) >= right[0]*((b-l)/w)
    reference = left if steep_left else right
    a, z = segment(-1,1), segment(1,1)
    al, ar = compare(reference,a), compare(reference,z)
    dl = compare(reference,segment(-1,2))[0]
    dr = compare(reference,segment(1,2))[0]
    same, across = (al[0],ar[0]) if steep_left else (ar[0],al[0])
    support, distant = max(same,across), max(dl,dr)
    apex = (max(0., 1.-abs(base.symmetric-base.lines)/w)
            if base.symmetric is not None and base.lines is not None else 0.)
    return Evidence(**finish.asdict(base), same=same, across=across, support=support, pair=min(same,across),
                    distant=distant, anywhere=max(support,distant), chain=max(min(al[0],dl),min(ar[0],dr)),
                    exterior=compare(a,z)[0], inner=compare(left,right)[0], spacing=min(b-l,r-b)/max(b-l,r-b),
                    apex=apex, outer_strength=max(al[1],ar[1]))


FIT_LEVELS = (1/16,1/4,1/2,3/4,.9,.97,.99,.999,1-2**-16,1-2**-30)
GRID = {f: FIT_LEVELS for f in GEOMETRY}
GRID.update(inner=(1/64,1/16,1/4,1/2,3/4,.9,.99), spacing=(1/64,1/16,1/4,1/2,3/4,.9),
            outer_strength=(1/16,1/4,.4,.49,.5,.51,.6,.75,.9),
            radius=(1/512,1/128,1/32,1/8,1/2,1.,2.))
ATOMS = {f"{f}-{op}-{t:.14g}":(f,op,t) for f,levels in GRID.items() for t in levels for op in ("ge","le")}
PRIMARY = tuple(name for name,(f,op,t) in ATOMS.items() if f in ("support","anywhere") and op=="ge" and t>=.75)


def secondary():
    yield from ((a,) for a in sorted(ATOMS))
    for a,b in combinations(sorted(ATOMS),2):
        fa,oa,ta=ATOMS[a]
        fb,ob,tb=ATOMS[b]
        if fa!=fb or (oa=="ge" and ob=="le" and ta<tb):
            yield a,b


def primary_options(atoms):
    for first in PRIMARY:
        if first not in atoms and not (len(atoms)==1 and atoms[0] in PRIMARY and first>=atoms[0]):
            yield first


@lru_cache(maxsize=64)
def parse(name):
    if name=="native":
        return ()
    if name=="always-v":
        return ((),)
    groups = tuple(tuple(ATOMS[a] for a in part.split("&")) for part in name.split("|"))
    if len(groups)>2 or len(groups[-1])>2 or (len(groups)==2 and len(groups[0])!=1):
        raise ValueError("invalid flank rule")
    return groups


def accepts(groups, shape):
    return shape is not None and any(all((getattr(shape,k)>=t if op=="ge" else getattr(shape,k)<=t)
                                         for k,op,t in group) for group in groups)


def choose(groups, shape, offers, native):
    return offers[finish.ACTIONS.index(("symmetric",1.))] if accepts(groups, shape) else native


@lru_cache(maxsize=8)
def kernel(name):
    """Isolate the new rule registry while reusing the frozen physical-callback implementation."""
    original = finish.run_rule
    context = dict(original.__globals__, RULES={name:parse(name)}, valley=valley, choose=choose)
    return FunctionType(original.__code__, context, original.__name__, original.__defaults__, original.__closure__)


def run_rule(name,fun,bounds,budget,capture=False):
    return kernel(name)(name,fun,bounds,budget,capture=capture)
