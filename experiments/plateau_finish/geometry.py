"""Observable plateau runs beyond the nearest points of a candidate V."""
from dataclasses import dataclass
from itertools import product
import math

STARTS=(2,3,4)
LENGTHS=(1,2,3,4,6,8)
TOLERANCES=(0.,2**-36,2**-24,2**-16,2**-10,2**-6,1/16,1/8)
EXTENTS=(0.,.5,1.,2.,4.,8.,16.)
SUPPORT=("both","either","toward","away")
# (scope, maximum clipped-V residual, minimum excess clipped-quadratic residual).
MODELS=(("flat",None,0.,0.),("wing-exact",0,2**-20,0.),("wing-close",0,1/64,0.),
        ("pair-exact",1,2**-20,0.),("pair-close",1,1/256,0.),("pair-loose",1,1/16,0.),
        ("wing-witness",0,1/256,1/4096),("pair-witness",1,1/256,1/4096),
        ("pair-clear",1,1/64,1/32),("pair-advantage",1,1/8,1/8))
FIELDS=5+2*len(LENGTHS)
INVALID=-1.


@dataclass(frozen=True)
class Rule:
    start: int
    length: int
    tolerance: float
    extent: float
    support: str
    model: str

    @property
    def id(self):
        return (f"s{self.start}-n{self.length}-t{TOLERANCES.index(self.tolerance)}-"
                f"x{EXTENTS.index(self.extent)}-{self.support}-{self.model}")


def rules():
    for a in product(STARTS,LENGTHS,TOLERANCES,EXTENTS,SUPPORT,(m[0] for m in MODELS)):
        yield Rule(*a)


def features(points,v):
    """Six rows, V-facing then opposite, with plateau origins two to four samples out."""
    xs=sorted(points)
    i=min(range(len(xs)),key=lambda j:points[xs[j]])
    bottom=xs[i]
    low,high=points[bottom],max(points.values())
    invalid=(INVALID,)*FIELDS
    if not 0<i<len(xs)-1 or high==low:
        return (invalid,)*6
    f=1. if math.isfinite(high-low) else .5
    span=high*f-low*f
    width=xs[i+1]-xs[i-1]
    def point(j):
        return ((xs[j]-bottom)/width,(points[xs[j]]*f-low*f)/span)
    left,yl=point(i-1)
    right,yr=point(i+1)
    m1,m2=yl/-left,yr/right
    slope=max(m1,m2)
    if slope<=0.:
        return (invalid,)*6
    vertex=(v-bottom)/width
    qa=(m1+m2)/(right-left)
    qb=m2-qa*right
    toward=1 if v>bottom else -1
    def side(sign):
        return [point(i+sign*j) for j in range(13) if 0<=i+sign*j<len(xs)]
    sides=(side(toward),side(-toward))
    def errors(samples,cap):
        ev=eq=0.
        for t,y in samples:
            pv=slope*(abs(t-vertex)-abs(vertex))
            pq=t*(qa*t+qb)
            ev=max(ev,abs(y-min(cap,pv))/cap)
            eq=max(eq,abs(y-min(cap,pq))/cap)
        return ev,eq
    rows=[]
    for flank in sides:
        for start in STARTS:
            if len(flank)<=start or flank[start][1]<=0.:
                rows.append(invalid)
                continue
            x,cap=flank[start]
            half=cap/slope+abs(vertex)
            wing=errors(flank[2:start+1],cap)
            pair=(errors(sides[0][2:5]+sides[1][2:5],cap) if min(map(len,sides))>=5 else (INVALID,INVALID))
            flats=[]
            spans=[]
            for length in LENGTHS:
                end=start+length
                if end>=len(flank):
                    flats.append(INVALID)
                    spans.append(INVALID)
                    continue
                seg=flank[start:end+1]
                flats.append(max(abs((b-a)/(u-t))/slope for (t,a),(u,b) in zip(seg,seg[1:])))
                spans.append(abs(flank[end][0]-x)/half)
            rows.append((cap,*wing,*pair,*flats,*spans))
    return tuple(rows)


def accepts(rule,rows):
    if rule is None:
        return False
    idx=LENGTHS.index(rule.length)
    _,scope,limit,adv=next(m for m in MODELS if m[0]==rule.model)
    def side(group):
        for start,row in zip(STARTS,group,strict=True):
            cap=row[0]
            flat=row[5+idx]
            extent=row[5+len(LENGTHS)+idx]
            if start>rule.start or cap<=0 or not 0<=flat<=rule.tolerance or extent<rule.extent:
                continue
            if scope is not None:
                ev,eq=row[1+2*scope:3+2*scope]
                if not 0<=ev<=limit or (adv and eq-ev<adv):
                    continue
            return True
        return False
    a,b=side(rows[:3]),side(rows[3:])
    return {"both":a and b,"either":a or b,"toward":a,"away":b}[rule.support]
