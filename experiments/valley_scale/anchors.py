"""Independent estimates of the external trough's height from previously paid points."""
from itertools import combinations
import math
from functools import lru_cache
import json
from pathlib import Path

from experiments.valley_scale.design import RADII

NAMES=("linear","square_root","log","reciprocal","quartic")


def peak(left, middle, right, dl, dr):
    up=(middle-left)/dl
    down=(right-middle)/dr
    curve=(down-up)/(dl+dr)
    if curve>=0.:
        return None
    slope=down-curve*dr
    x=-.5*slope/curve
    return (x,middle+.5*slope*x) if -dl<x<dr else None


def quartic(t,values,start):
    c=list(values)
    for order in range(1,5):
        for j in range(4,order-1,-1):
            c[j]=(c[j]-c[j-1])/(t[j]-t[j-order])
    def at(x):
        v=c[4];g=h=0.
        for k in (3,2,1,0):
            u=x-t[k]
            h=h*u+2.*g
            g=g*u+v
            v=v*u+c[k]
        return v,g,h
    x=start
    for _ in range(3):
        _,g,h=at(x)
        if h>=0.:
            return None
        trial=x-g/h
        if trial<=t[1]:
            trial=(x+t[1])*.5
        elif trial>=t[3]:
            trial=(x+t[3])*.5
        x=trial
    v,_,h=at(x)
    return v if h<0. and t[1]<x<t[3] else None


def features(points, apex):
    xs=sorted(points)
    ys=[points[x] for x in xs]
    best=min(range(len(xs)),key=ys.__getitem__)
    high=max(ys)
    depth=high-apex
    errors=[2.]*5
    for j in range(1,len(xs)-1):
        if abs(j-best)<4 or not ys[j]<min(ys[j-1],ys[j+1]):
            continue
        scale=max(xs[j]-xs[j-1],xs[j+1]-xs[j])
        dl=(xs[j]-xs[j-1])/scale;dr=(xs[j+1]-xs[j])/scale
        u=[(high-ys[k])/depth for k in (j-1,j,j+1)]
        raw=peak(*u,dl,dr)
        if raw:
            errors[0]=min(errors[0],abs(2.*raw[1]-1.))
            if j>=2 and j+2<len(xs):
                five=range(j-2,j+3)
                v=quartic([(xs[k]-xs[j])/scale for k in five],[(high-ys[k])/depth for k in five],raw[0])
                if v is not None:
                    errors[4]=min(errors[4],abs(2.*v-1.))
        if min(u)<=0.:
            continue
        for k,transform in ((1,math.sqrt),(2,math.log),(3,lambda value:-1./value)):
            result=peak(*(transform(v) for v in u),dl,dr)
            if not result:
                continue
            value=result[1]
            if k==1:
                v=value*value
            elif k==2:
                if value>=1.: continue
                v=math.exp(value)
            else:
                if value>=0.: continue
                v=-1./value
            errors[k]=min(errors[k],abs(2.*v-1.))
    return tuple(errors)


def candidates():
    yield (),0.
    for n in (1,2):
        for columns in combinations(range(5),n):
            for threshold in RADII:
                yield columns,threshold


def accepts(rule,features):
    cols,tolerance=rule
    if not cols:
        return False
    yes=features[cols[0]]<=tolerance
    for col in cols[1:]:
        yes=yes & (features[col]<=tolerance)
    return yes


@lru_cache(maxsize=6)
def locked(name="anchor"):
    choice=json.loads(Path(__file__).with_name("results").joinpath("anchor-selection.json").read_text())
    i=choice["primary"] if name=="anchor" else choice["champions"][name.removeprefix("anchor_")]
    return tuple(candidates())[i]
