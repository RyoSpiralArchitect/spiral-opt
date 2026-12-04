"""Dimensionless features of the paid neighborhood of the incumbent."""
from itertools import product
import math

RADII = (1/16, 1/8, 1/4, 1/2, 1.)
METRICS = ("backtrack", "slope_rebound", "bottom_curvature", "peak_curvature")
THRESHOLDS = {
    "backtrack": (2**-16, 2**-12, 2**-10, 2**-8, 2**-6, 1/16, 1/8, 1/4),
    "slope_rebound": (1/32, 1/16, 1/8, 1/4, 1/2, 3/4),
    "bottom_curvature": (4, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048),
    "peak_curvature": (4, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048),
}


def rules():
    """One atom or one reversal atom OR one curvature atom at the same scale."""
    for radius in RADII:
        atoms = [(name,t) for name in METRICS for t in THRESHOLDS[name]]
        for atom in atoms:
            yield radius, (atom,)
        for first, second in product(atoms[:14], atoms[14:]):
            yield radius, (first, second)


def name(rule):
    radius, atoms = rule
    return "r"+format(radius,"g")+"-"+ "-or-".join(key+"-"+format(t,".10g") for key,t in atoms)


def rule_table():
    return {name(rule):rule for rule in rules()}


def features(points, bounds, budget, radius):
    """Use outward samples up to radius scout spacings and resolve coordinates at radius/64."""
    xs=sorted(points)
    i=min(range(len(xs)),key=lambda j:points[xs[j]])
    bottom=xs[i]
    low=points[bottom]
    high=max(points.values())
    factor=1. if math.isfinite(high-low) else .5
    span=high*factor-low*factor
    if not span:
        return (0.,)*4
    spacing=(bounds[1]-bounds[0])/(budget-49)
    backtrack=rebound=peak_curvature=0.
    near=[]
    for side in (-1,1):
        distances,heights,slopes=[0.],[0.],[]
        peak=0.
        for j in range(i+side,len(xs) if side>0 else -1,side):
            distance=abs(xs[j]-bottom)/spacing
            if distance>radius:
                break
            step=distance-distances[-1]
            if step<radius/64:
                continue
            y=(points[xs[j]]*factor-low*factor)/span
            slope=(y-heights[-1])/step
            if slopes:
                curvature=2*abs(slope-slopes[-1])/(distance-distances[-2])
                peak_curvature=max(peak_curvature,curvature)
            backtrack=max(backtrack,peak-y)
            peak=max(peak,y)
            distances.append(distance)
            heights.append(y)
            slopes.append(slope)
        near.append((distances[1],slopes[0]) if slopes else None)
        magnitude=max(map(abs,slopes),default=0.)
        if len(slopes)>=3 and magnitude:
            # Largest drop and recovery around the same intermediate secant.
            left_peak=slopes[0]
            suffix=slopes.copy()
            for j in range(len(slopes)-2,-1,-1):
                suffix[j]=max(suffix[j],suffix[j+1])
            for j in range(1,len(slopes)-1):
                rebound=max(rebound,(min(left_peak,suffix[j+1])-slopes[j])/magnitude)
                left_peak=max(left_peak,slopes[j])
    curvature=0.
    if near[0] is not None and near[1] is not None:
        (dl,sl),(dr,sr)=near
        curvature=2*(sl+sr)/(dl+dr)
    return backtrack,rebound,curvature,max(curvature,peak_curvature)


def mask(rule, values):
    return sum(1<<i for i,(key,t) in enumerate(rule[1]) if values[METRICS.index(key)]>=t)
