"""Use the observed height of the exterior flanks to choose the last paid point."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from types import FunctionType

from experiments.flank_gate import solver as prior

finish=prior.finish


@dataclass(frozen=True)
class Evidence(prior.Evidence):
    edge_height: float


def valley(points,bounds,budget):
    shape=prior.valley(points,bounds,budget)
    if shape is None: return None
    xs=sorted(points); i=xs.index(shape.bottom)
    low=points[shape.bottom]; high=max(points.values())
    factor=.5 if high-low==float("inf") else 1.
    span=high*factor-low*factor
    height=max(((points[xs[j]]*factor-low*factor)/span for j in (i-2,i+2) if 0<=j<len(xs)),default=0.)
    return Evidence(**asdict(shape),edge_height=height)


LEVELS={"edge_height":(.8,.85,.9,.94,.95,.96,.97,.98,63/64,.99,1.-2**-16,1.),
        "soft":(.4,.45,.49,.5-2**-16,.5,.5+2**-16,.51,.55,.6,.65,.75,1.),
        "radius":(1/32,1/16,1/8,1/4,3/8,.45,.48,.49,.5),
        "tail":(1/16,1/8,1/4,.4,.5,.6,2/3,.7,.75,.8,.85,.9,.95)}
TAIL=(("across","ge"),("inner","le"),("support","ge"),("outer_strength","ge"))
def atom(name,op,number):
    return f"{name}-{op}-{number:.14g}"


ATOMS={}
for feature,op,levels in (("edge_height","le","edge_height"),("outer_strength","le","soft"),("radius","ge","radius"),
                          *((k,op,"tail") for k,op in TAIL)):
    for t in LEVELS[levels]:
        ATOMS[atom(feature,op,t)]=(feature,op,t)


def rule_groups():
    yield "native",()
    yield "always-v",((),)
    tails=[(atom("radius","ge",radius),atom(k,op,t)) for radius in LEVELS["radius"]
           for k,op in TAIL for t in LEVELS["tail"]]
    for threshold in LEVELS["edge_height"]:
        for soft in LEVELS["soft"]:
            core=(atom("edge_height","le",threshold),atom("outer_strength","le",soft))
            name="&".join(core)
            yield name,(core,)
            for tail in tails: yield name+"|"+"&".join(tail),(core,tail)


@lru_cache(maxsize=16)
def parse(name):
    if name=="native": return ()
    if name=="always-v": return ((),)
    return tuple(tuple(ATOMS[a] for a in part.split("&")) for part in name.split("|"))


@lru_cache(maxsize=4)
def kernel(name):
    entry=finish.run_rule
    env=dict(entry.__globals__,valley=valley,choose=prior.choose,RULES={name:parse(name)})
    return FunctionType(entry.__code__,env,entry.__name__,entry.__defaults__,entry.__closure__)


def run_rule(name,fun,bounds,budget,capture=False):
    return kernel(name)(name,fun,bounds,budget,capture=capture)
