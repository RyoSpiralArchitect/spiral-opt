"""Search only on the common paid prefix. The training table never receives outcome columns."""
from dataclasses import dataclass
from itertools import product
import math

from experiments.offset_v import layout

CALIBRATE = 262_144
DISTANCE = tuple(2.**k for k in range(-7,1))
ERROR = (*DISTANCE,math.inf)
TOLERANCE = tuple(2.**-k for k in (46,40,36,32,28,24,16,10))
KINDS = ("none","local","scaled","raw","both","either")
SPLITS = ("all","improved","unimproved")
SLOPES = (("none",0),*product(KINDS[1:],range(len(TOLERANCE))))
STRESS = 524_288
OFF_GRID = tuple((1,f,w,r) for r,f,w in product((0,2,3),range(3),(.014,.021)))


@dataclass(frozen=True)
class Rule:
    kind: str
    tolerance: int
    split: str
    distance: int
    error: int

    def accepts(self, obs, modes):
        if obs is None or obs["distance"] > DISTANCE[self.distance] or obs["error"] > ERROR[self.error]:
            return False
        if self.split != "all" and obs["improved"] != (self.split=="improved"):
            return False
        if self.kind == "none":
            return True
        tol = TOLERANCE[self.tolerance]
        if self.kind == "local":
            return obs["local"] <= tol
        def close(key):
            return any(abs(obs[key]/v-1.)<=tol for v in modes[key])
        if self.kind == "both":
            return close("raw") and close("scaled")
        if self.kind == "either":
            return close("raw") or close("scaled")
        return close(self.kind)


RULES = (None,*(Rule(k,t,a,b,c) for (k,t),a,b,c in product(
    SLOPES,SPLITS,range(len(DISTANCE)),range(len(ERROR)))))
ALL = RULES.index(Rule("none",0,"all",7,8))


def matched(rule, **changes):
    from dataclasses import replace
    return RULES.index(replace(RULES[rule],**changes))


def populations(stress=False):
    cells = OFF_GRID if stress else layout.CELLS
    groups = {"all":tuple(range(len(cells)))}
    for i,name in enumerate(("linear","quadratic","ripple_decoy")):
        groups[name] = tuple(s for s,c in enumerate(cells) if c[1]==i)
    if not stress:
        groups["nominal_primary"] = layout.NOMINAL
    for i,name in enumerate(layout.REGIMES):
        slots = tuple(s for s,(tick,f,w,r) in enumerate(cells) if tick==1 and f==0 and r==i)
        if slots:
            groups[name] = slots
    return groups
