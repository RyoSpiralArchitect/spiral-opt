"""Local clipped-V fit, competing smooth fits and short-flank evidence."""
from dataclasses import dataclass
from itertools import product
import math
from experiments.background_crossing import geometry

TOLERANCES=tuple(2.**-p for p in (36,24,14))


@dataclass(frozen=True)
class Guard:
    window: int
    tolerance: int
    veto: int
    span: int
    point: int


RULES=(None,*(Guard(*v) for v in product(range(5),range(3),range(3),range(4),range(3))))


def supports(rule,features):
    linear,quadratic,smooth,span=features
    return (0<=linear<=TOLERANCES[rule.tolerance] and
            (rule.veto==0 or (quadratic if rule.veto==1 else smooth)>2.**-12) and
            (rule.span==0 or (span>=0 if rule.span==1 else 8.<=span<(9. if rule.span==2 else 8.5))))


def features(points,vertex,model,profile):
    missing=(-1.,0.,0.,-1.)
    if model[0]==5: return missing
    xs=sorted(points);ys=[points[x] for x in xs];i=min(range(len(xs)),key=ys.__getitem__)
    if i<3 or i+3>=len(xs): return missing
    b,y=xs[i],ys[i]
    steep=max((ys[i-1]-y)/(b-xs[i-1]),(ys[i+1]-y)/(xs[i+1]-b))
    amp,_=geometry.amplitudes(xs,ys,i);drop=2*amp;height=max(ys)-drop
    pred=y-steep*abs(vertex-b)
    if not pred<height<y: return missing
    sign=1 if vertex>b else -1
    cross=b+sign*((y-height)/steep)
    left=max(ys[i-3],ys[i-2]);right=max(ys[i+2],ys[i+3])
    js=(-3,-2,-1,1,2,3)
    def error(x,gradient,power):
        return max(abs(min(left if j<0 else right,height+(gradient*abs(xs[i+j]-x))**power)-ys[i+j])/drop for j in js)
    linear=error(cross,steep,1.)
    dx=abs(xs[i-sign]-b)
    matches=[]
    for power in (1.5,2.,3.):
        lo=(y-height)**(1./power)
        hi=(ys[i-sign]-height)**(1./power)
        best=2.
        for same in (1.,-1.):
            gradient=(hi-same*lo)/dx
            if gradient<=0: continue
            x=b+sign*same*lo/gradient
            if xs[i-1]<x<xs[i+1]:
                best=min(best,error(x,gradient,power))
        matches.append(best)
    return linear,matches[1],min(matches),profile[4] if profile[5]==0 else -1.
