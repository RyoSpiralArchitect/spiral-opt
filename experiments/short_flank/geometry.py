"""Evidence from one fixed long interval and successive paid points on the shorter flank."""
from dataclasses import dataclass
from itertools import product
import math

DEPTHS=(2,3,4,5,6,7,8,9,10,12,16,24)
MAX_DEPTH=max(DEPTHS)
REACHES=(tuple(("half",v) for v in (2.,2.5,3.,3.5,4.,4.5,5.,5.5,6.,6.5,7.,8.,10.,12.,16.))
         +tuple(("long",v) for v in (.5,.625,.75,.875,1.,1.125,1.25,1.5,2.)))
SLOPES=(0.,2**-48,2**-36,2**-24,2**-16,2**-10,2**-6,1/16)
# Optional vertical excursion from the short origin or the fixed long plateau level.
GUARDS=(("none",0.),("own",0.),("own",2**-20),("own",2**-12),("own",1/256),("own",1/32),
        ("common",0.),("common",2**-20),("common",1/1024),("common",1/16))
MODES=("exact","up-to")
STATUS=("missing","equal_extents","long_below_four","long_not_flat","eligible")
MISSING=(-1.,-1.,-1.,-1.)


@dataclass(frozen=True)
class Rule:
    depth: int
    mode: str
    units: str
    reach: float
    tolerance: float
    guard: str
    drift: float

    @property
    def id(self):
        return (f"d{self.depth}-{self.mode}-r{REACHES.index((self.units,self.reach)):02d}"
                f"-t{SLOPES.index(self.tolerance)}-g{GUARDS.index((self.guard,self.drift)):02d}")


def rules():
    for d,mode,(units,target),tol,(kind,amp) in product(DEPTHS,MODES,REACHES,SLOPES,GUARDS):
        yield Rule(d,mode,units,target,tol,kind,amp)


@dataclass(frozen=True)
class Profile:
    status: int
    long_side: int
    long_span: float
    short_span: float
    long_slope: float
    short_slope: float
    runs: tuple


def profile(points,v,previous_rows):
    """Fix the roles at the initial 2→3 interval before inspecting any more points."""
    flanks=(previous_rows[0],previous_rows[3])
    if any(row[0]<=0. or row[5]<0. or row[11]<0. for row in flanks):
        return Profile(0,2,-1.,-1.,-1.,-1.,())
    which=int(flanks[1][11]>flanks[0][11])
    long,short=flanks[which],flanks[1-which]
    identity=(which,long[11],short[11],long[5],short[5])
    status=1 if long[11]==short[11] else 2 if long[11]<4. else 3 if long[5]!=0. else 4
    if status!=4:
        return Profile(status,*identity,())
    xs=sorted(points)
    i=min(range(len(xs)),key=lambda j:points[xs[j]])
    bottom=xs[i]
    low,high=points[bottom],max(points.values())
    factor=1. if math.isfinite(high-low) else .5
    yrange=high*factor-low*factor
    width=xs[i+1]-xs[i-1]
    def point(j):
        return (xs[j]-bottom)/width,(points[xs[j]]*factor-low*factor)/yrange
    left,yl=point(i-1)
    right,yr=point(i+1)
    steep=max(yl/-left,yr/right)
    vertex=(v-bottom)/width
    toward=1 if v>bottom else -1
    sign=toward if which==1 else -toward
    origin,cap=point(i+2*sign)
    half=cap/steep+abs(vertex)
    x0,y0=origin,cap
    max_slope=own=0.
    common=abs(cap-long[0])/max(cap,long[0])
    rows=[]
    for depth in range(1,MAX_DEPTH+1):
        j=i+(2+depth)*sign
        if not 0<=j<len(xs):
            rows.extend([MISSING]*(MAX_DEPTH-depth+1))
            break
        x,y=point(j)
        max_slope=max(max_slope,abs((y-y0)/(x-x0))/steep)
        own=max(own,abs(y-cap)/cap)
        common=max(common,abs(y-long[0])/max(cap,long[0]))
        rows.append((abs(x-origin)/half,max_slope,own,common))
        x0,y0=x,y
    return Profile(4,*identity,tuple(rows))


def decision(rule,p):
    """Return the first accepted short-side interval count, or zero for the incumbent."""
    if rule is None or p.status!=4:
        return 0
    target=rule.reach if rule.units=="half" else rule.reach*p.long_span
    if p.short_span>=target:
        return 0
    depths=(rule.depth,) if rule.mode=="exact" else range(2,rule.depth+1)
    for d in depths:
        span,slope,own,common=p.runs[d-1]
        if span<target or not 0.<=slope<=rule.tolerance:
            continue
        if rule.guard=="own" and own>rule.drift or rule.guard=="common" and common>rule.drift:
            continue
        return d
    return 0
