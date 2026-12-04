"""Bilateral secant persistence in the paid neighborhood of a proposed V apex."""
from dataclasses import dataclass
from itertools import product
import math

MODELS = ("inner", "apex", "chain")
DEPTHS = (1, 2, 3)
LEVELS = (2**-20, 2**-12, 1/256, 1/64, 1/32, 1/16, 1/8, 1/4, 3/8,
          1/2, 5/8, 3/4, 7/8, 15/16, .97, .99, .999, 1-2**-20, 1-2**-36, 1.)
# Toward the V and away from it, respectively. At depth one chain and inner coincide.
SPECS = tuple((model, depth) for model in MODELS for depth in DEPTHS if (model,depth)!=("chain",1))


@dataclass(frozen=True)
class Rule:
    model: str
    toward_depth: int
    away_depth: int
    ordered: bool
    a: float
    b: float

    @property
    def id(self):
        order = "strength" if self.ordered else "direction"
        return f"{self.model}-d{self.toward_depth}{self.away_depth}-{order}-t{LEVELS.index(self.a):02d}-{LEVELS.index(self.b):02d}"


def rules():
    for model in MODELS:
        depths = DEPTHS if model!="chain" else (2,3)
        for dt, da in product(depths, repeat=2):
            for a,b in product(LEVELS,repeat=2):
                yield Rule(model,dt,da,False,a,b)
                if a<=b:
                    yield Rule(model,dt,da,True,a,b)


def match(p,q):
    rise,width=p
    other,length=q
    if min(rise,width,other,length)<=0.:
        return 0.
    scale=max(width,length)
    u=rise*(length/scale)
    v=other*(width/scale)
    return min(u,v)/max(u,v) if max(u,v)>0. else 0.


def evidence(points,v):
    """Return a toward/away pair for every reference model and exterior depth."""
    xs=sorted(points)
    i=min(range(len(xs)), key=lambda j:points[xs[j]])
    bottom=xs[i]
    low,high=points[bottom],max(points.values())
    factor=1. if math.isfinite(high-low) else .5
    span=high*factor-low*factor
    def height(j):
        return (points[xs[j]]*factor-low*factor)/span
    toward=1 if v>bottom else -1
    def flank(side):
        segments=[]
        for k in range(4):
            j=i+side*k
            end=j+side
            if not (0<=j<len(xs) and 0<=end<len(xs)):
                segments.append((0.,1.))
            else:
                segments.append((height(end)-height(j),abs(xs[end]-xs[j])))
        return segments
    sides=(flank(toward),flank(-toward))
    p,q=(side[0] for side in sides)
    w=max(p[1],q[1])
    steep=p if p[0]*(q[1]/w)>=q[0]*(p[1]/w) else q
    rows=[]
    for model,depth in SPECS:
        pair=[]
        for seg in sides:
            ratios=[]
            for j in range(1,depth+1):
                reference=steep if model=="apex" else seg[j-1] if model=="chain" else seg[0]
                ratios.append(match(reference,seg[j]))
            pair.append(min(ratios))
        rows.append(tuple(pair))
    return tuple(rows)


def retains(rule, values):
    if rule is None:
        return False
    x=values[SPECS.index((rule.model,rule.toward_depth))][0]
    y=values[SPECS.index((rule.model,rule.away_depth))][1]
    if rule.ordered:
        x,y=sorted((x,y))
    return x>=rule.a and y>=rule.b
