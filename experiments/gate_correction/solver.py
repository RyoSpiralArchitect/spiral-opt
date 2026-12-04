"""Correct a two- or four-call finish using only the common paid prefix."""
from functools import lru_cache
import importlib.util
from itertools import combinations

from experiments.gate_sweep import solver as original
from experiments.gate_sweep.followup import LOCKED_RULE as PREVIOUS
from experiments.gate_sweep.followup import policy as previous


EXTRA = ("spacing_balance","slope_balance","one_straight_flank","two_straight_flanks",
         "shoulder_fraction","flat_steps","best_age")
FEATURE_NAMES = (*original.FEATURE_NAMES,*EXTRA)


def balance(a,b):
    largest=max(a,b)
    return min(a,b)/largest if largest>0 and min(a,b)>0 else 0.0


def features(paid,bounds):
    out=original.features(paid,bounds)
    samples=dict(paid)
    xs=sorted(samples)
    ys=[samples[x] for x in xs]
    low,high=min(ys),max(ys)
    age=next(i for i,(_,y) in enumerate(paid) if y==low)
    out["best_age"]=min(44,len(paid)-1-age)
    out["flat_steps"]=sum(a==b for a,b in zip(ys,ys[1:]))/(len(ys)-1) if len(ys)>1 else 1.0
    outer=out["outer"]
    out["shoulder_fraction"]=min(1.0,out["shoulder"]/outer) if outer>0 else 0.0
    start=ys.index(low)
    end=start
    while end+1<len(ys) and ys[end+1]==low:
        end+=1
    i=(start+end)//2
    left=max(0,i-1)
    right=min(len(xs)-1,i+1)
    dl,dr=xs[i]-xs[left],xs[right]-xs[i]
    out["spacing_balance"]=balance(dl,dr)
    # Common rescaling cancels both affine scales in the slope ratios and
    # keeps the subtraction finite when the objective spans both float extremes.
    scale=1.0 if high-low<float("inf") else 0.5
    width=xs[right]-xs[left]
    def rise(a,b):
        return ys[b]*scale-ys[a]*scale
    out["slope_balance"]=balance(rise(i,left)*(dr/width),rise(i,right)*(dl/width)) if width else 0.0

    def straight(side):
        j,k=i+side,i+2*side
        if not 0<=k<len(xs):
            return 0.0
        width=abs(xs[k]-xs[i])
        near=abs(xs[j]-xs[i])/width
        far=abs(xs[k]-xs[j])/width
        return balance(rise(i,j)*far,rise(j,k)*near)
    a,b=straight(-1),straight(1)
    out["one_straight_flank"],out["two_straight_flanks"]=max(a,b),min(a,b)
    return out


GRID = {
    "shoulder":(1/1024,1/64,1/8,1/4,1/2,3/4),
    "outer":(1/16,1/4,1/2,3/4,7/8),
    "isolation":(1/16,1/4,1/2,3/4),
    "median_depth":(1/2,3/4,7/8),
    "resolution":(1/512,1/128,1/32,1/8,1/2),
    "balance":(1/16,1/4,1/2,3/4),
    "gain4":(1/1024,1/64,1/8,1/4,1/2),
    "gain12":(1/64,1/8,1/2),
    "gain24":(1/64,1/8,1/2),
    "gain_share4":(1/8,1/2,7/8),
    "vertex_gain":(1/4096,1/256,1/64),
    "spacing_balance":(1/16,1/4,1/2,3/4),
    "slope_balance":(1/16,1/4,1/2,3/4,7/8),
    "one_straight_flank":(1/2,3/4,7/8,31/32),
    "two_straight_flanks":(1/4,1/2,3/4,7/8),
    "shoulder_fraction":(1/16,1/4,1/2,3/4),
    "flat_steps":(1/16,1/2,7/8),
    "best_age":(2,4,8,16,32),
}
ATOMS = {f"{k}-{op}-{v:.12g}":(k,op,v) for k,levels in GRID.items() for v in levels for op in ("ge","le")}


def regions():
    yield "off",()
    yield "any",()
    for name,clause in ATOMS.items():
        yield name,(clause,)
    for a,b in combinations(sorted(ATOMS),2):
        ca,cb=ATOMS[a],ATOMS[b]
        if ca[0]!=cb[0] or (ca[1]=="ge" and cb[1]=="le" and ca[2]<cb[2]):
            yield a+"+"+b,(ca,cb)


@lru_cache(maxsize=16)
def parse(rule):
    admit,veto=rule.split("__veto__")
    if not admit.startswith("admit__"):
        raise ValueError("invalid rule")
    def decode(name):
        if name=="off":
            return None
        if name=="any":
            return ()
        keys=name.split("+")
        if len(keys)>2 or any(k not in ATOMS for k in keys):
            raise ValueError(f"invalid region {name!r}")
        return tuple(ATOMS[k] for k in keys)
    return decode(admit[len("admit__"):]),decode(veto)


def applies(clauses,values):
    return clauses is not None and all(
        (values[key]>=v if op=="ge" else values[key]<=v) for key,op,v in clauses)


def choose_cutoff(rule,values):
    admit,veto=parse(rule)
    prior=previous.choose_cutoff(PREVIOUS,values)
    if prior==2:
        return 4 if applies(admit,values) else 2
    return 2 if applies(veto,values) else 4


@lru_cache(maxsize=4)
def kernel(rule):
    parse(rule)
    spec=importlib.util.spec_from_file_location("experiments.gate_correction._kernel",original.__file__)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RULES={rule:True}
    module.features=features
    module.FEATURE_NAMES=FEATURE_NAMES
    module.choose_cutoff=choose_cutoff
    return module


def run_rule(rule,fun,bounds,budget,capture=False):
    return kernel(rule).run_rule(rule,fun,bounds,budget,capture=capture)
