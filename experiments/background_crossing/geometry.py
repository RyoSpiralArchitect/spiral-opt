"""Infer a background amplitude and project a paid V slope to the predicted height."""
import math
from statistics import median

from experiments.background_crossing import design


def amplitudes(xs, ys, bottom):
    high = max(ys)
    scale = high-ys[bottom]
    z = [math.log((high-y)/scale) if high>y and (high-y)/scale>0 else -math.inf for y in ys]
    directions = [[], []]
    for k in range(len(xs)-3):
        if not (k+3<bottom-3 or k>bottom+3):
            continue
        a,b,c,d=z[k:k+4]
        up=a<b<c<d
        if not (up or a>b>c>d) or not (math.isfinite(a) and math.isfinite(d)):
            continue
        best=math.inf
        value=None
        for start,step in ((k,1),(k+3,-1)):
            span=xs[start+3*step]-xs[start]
            t=(xs[start+step]-xs[start])/span
            u=(xs[start+2*step]-xs[start])/span
            if not 0.<t<u<1.:
                continue
            a,b,c,d=(z[start+j*step] for j in range(4))
            slope=(b-a)/t
            qa=((c-b)/(u-t)-slope)/u
            if not qa<0:
                continue
            qb=slope-qa*t
            peak=-.5*qb/qa
            if not (1.<peak<=9. if d>a else -8.<=peak<0.):
                continue
            error=abs(a+(qa+qb)-d)
            if not (error<=2.**-46 and error<best):
                continue
            try:
                amp=scale*math.exp(a+.5*qb*peak)
            except OverflowError:
                continue
            if amp>0 and math.isfinite(amp):
                best,value=error,amp
        if value is not None:
            directions[int(up)].append(value)
    all_values=directions[0]+directions[1]
    either=median(all_values) if all_values else 0.
    bilateral=0.
    if all(directions):
        a,b=map(median,directions)
        if abs(a-b)<=2.**-24*max(a,b):
            bilateral=.5*(a+b)
    return either,bilateral


def proposals(points,native,vertex):
    blank=(len(design.WINDOWS),(native,)*3)
    out=[blank]*6
    xs=sorted(points)
    ys=[points[x] for x in xs]
    i=min(range(len(xs)), key=ys.__getitem__)
    if i==0 or i+1==len(xs):
        return out
    b,y=xs[i],ys[i]
    high=max(ys)
    steep=max((ys[i-1]-y)/(b-xs[i-1]),(ys[i+1]-y)/(xs[i+1]-b))
    if not (steep>0 and high>y and math.isfinite(steep) and math.isfinite(high-y)):
        return out
    pred=y-steep*abs(vertex-b)
    sign=1 if vertex>b else -1
    for side,amp in enumerate(amplitudes(xs,ys,i)):
        if not (amp>0 and math.isfinite(amp)):
            continue
        for ladder,steps in enumerate((0,4,8)):
            hint=(high-pred)/amp
            ratio=min((1.5+j/steps for j in range(steps+1)), key=lambda a:abs(a-hint)) if steps else 2.
            drop=ratio*amp
            height=high-drop
            x=b+sign*((y-height)/steep)
            if not (height<y and math.isfinite(drop) and (b<x<xs[i+1] if sign>0 else xs[i-1]<x<b)):
                continue
            error=abs(pred-height)/drop
            window=next((j for j,limit in enumerate(design.WINDOWS) if error<=limit),len(design.WINDOWS))
            if window<len(design.WINDOWS):
                coords=tuple(native if q in points else q for q in (x,vertex+.5*(x-vertex),vertex))
                out[3*side+ladder]=(window,coords)
    return out
