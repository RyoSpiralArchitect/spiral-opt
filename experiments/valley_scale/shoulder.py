"""Extrapolate a local log-quadratic background from four paid monotone observations."""
from functools import lru_cache
import json
import math
from pathlib import Path
from itertools import product

TOLS=tuple(2.**-i for i in (46,36,26,18,12,8))

def features(points,apex):
    xs=sorted(points)
    ys=[points[x] for x in xs]
    b=min(range(len(xs)),key=ys.__getitem__)
    high=max(ys)
    depth=high-apex
    z=[math.log((high-y)/depth) if high>y else None for y in ys]
    out=[2.]*12
    for k in range(len(xs)-3):
        if not (k+3 < b-3 or k > b+3):
            continue
        zz=z[k:k+4]
        if any(v is None for v in zz):
            continue
        rising=zz[0]<zz[1]<zz[2]<zz[3]
        if not rising and not zz[0]>zz[1]>zz[2]>zz[3]:
            continue
        for reverse in (False,True):
            i=k+3 if reverse else k
            step=-1 if reverse else 1
            span=xs[i+3*step]-xs[i]
            t=(xs[i+step]-xs[i])/span; u=(xs[i+2*step]-xs[i])/span
            a,b1,c,d=(z[i+j*step] for j in range(4))
            slope=(b1-a)/t
            qa=((c-b1)/(u-t)-slope)/u
            if qa>=0.: continue
            qb=slope-qa*t
            peak=-.5*qb/qa
            if not (1.<peak<=9. if d>a else -8.<=peak<0.):
                continue
            residual=abs(a+(qa+qb)-d)
            if residual>TOLS[-1]:
                continue
            height=a+.5*qb*peak
            if height>=1.:
                continue
            error=abs(2.*math.exp(height)-1.)
            for j,tol in enumerate(TOLS):
                if residual<=tol:
                    idx=6*int(rising)+j
                    out[idx]=min(out[idx],error)
    return tuple(out)


def candidates():
    yield None
    yield from product(("one","both"),range(len(TOLS)),TOLS)


def accepts(rule,f):
    if rule is None: return False
    support,j,tol=rule
    a,b=f[j]<=tol,f[j+6]<=tol
    return (a|b) if support=="one" else (a&b)


@lru_cache(maxsize=1)
def locked():
    obj=json.loads(Path(__file__).with_name("results").joinpath("shoulder-selection.json").read_text())
    return tuple(candidates())[obj["primary"]],obj["integrate"]
