"""Scale-free inner shape of a paid valley inside the registered exterior band."""
from dataclasses import dataclass
from itertools import combinations, product
import math

FIELDS = ("toward_height", "away_height", "inner_slope_balance", "apex_depth_fraction",
          "toward_slope_match", "away_slope_match", "clipped_v_error", "clipped_quadratic_error",
          "vertex_separation", "bracket_rise_fraction")
SCALES = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
GRID = 2048
EXTERIOR = len(FIELDS)


def in_band(profile):
    if profile is None or profile.status != 4 or profile.short_span >= 6.5:
        return False
    span, slope, _, _ = profile.runs[1]
    return slope == 0. and 6.5 <= span < 7.


def shape(points, vertex):
    """Use the best paid point, its two nearest neighbors on each side and the proposed V apex."""
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    if i < 2 or i+2 >= len(xs):
        return None
    window = xs[i-2:i+3]
    ys = [points[x] for x in window]
    low, high = ys[2], max(ys)
    factor = 1. if math.isfinite(high-low) else .5
    height_scale = high*factor-low*factor
    width = window[3]-window[1]
    if height_scale <= 0. or not math.isfinite(width) or width <= 0.:
        return None
    x = [(v-window[2])/width for v in window]
    y = [(v*factor-low*factor)/height_scale for v in ys]
    if min(y[0], y[1], y[3], y[4]) <= 0.:
        return None
    left, right = y[1]/-x[1], y[3]/x[3]
    slope = max(left, right)
    apex = (vertex-window[2])/width
    if not x[1] < apex < x[3] or not math.isfinite(slope):
        return None
    fall = slope*abs(apex)
    cap = .5*(y[0]+y[4])
    qa = (left+right)/(x[3]-x[1])
    qb = right-qa*x[3]
    if not math.isfinite(qa) or qa <= 0.:
        return None
    toward, away = ((3,4),(1,0)) if apex > 0. else ((1,0),(3,4))
    def flank(j, k):
        outer = (y[k]-y[j])/abs(x[k]-x[j])
        match = min(outer,slope)/max(outer,slope) if outer > 0. else 0.
        return min(1., y[j]/y[k]), match
    th, tm = flank(*toward)
    ah, am = flank(*away)
    ev = eq = 0.
    for j,k in (toward,away):
        for t in (j,k):
            pv = slope*(abs(x[t]-apex)-abs(apex))
            pq = x[t]*(qa*x[t]+qb)
            ev = max(ev, abs(y[t]-min(pv,y[k]))/y[k])
            eq = max(eq, abs(y[t]-min(pq,y[k]))/y[k])
    # The two residuals and the bracket-scale rise are mapped monotonically to [0,1].
    values = (th, ah, min(left,right)/slope, fall/(cap+fall), tm, am,
              ev/(1.+ev), eq/(1.+eq), min(1.,abs(apex+qb/(2*qa))), slope/(slope+cap+fall))
    return values if all(math.isfinite(v) and 0. <= v <= 1. for v in values) else None


@dataclass(frozen=True, order=True)
class Window:
    field: int
    low: int
    high: int

    def bounds(self, expanded=False):
        # A quarter-window margin is used only during historical selection.
        pad = (self.high-self.low)/4 if expanded else 0.
        return max(0.,(self.low-pad)/GRID), min(1.,(self.high+pad)/GRID)

    def accepts(self, value, expanded=False):
        low, high = self.bounds(expanded)
        return low <= value and (value < high or high == 1. and value == 1.)


def windows(field):
    for bins in SCALES:
        width = GRID//bins
        for low in range(0,GRID-width+1,width//2):
            yield Window(field,low,low+width)


def rules(exterior=False):
    yield "parent", ()
    yield "whole-band", ()
    if exterior:
        for w in windows(EXTERIOR):
            yield label((w,)), (w,)
        return
    for j in range(len(FIELDS)):
        for w in windows(j):
            yield label((w,)), (w,)
    # Pair coarse shape intervals so either feature can disambiguate the other.
    coarse = [[Window(j,k*GRID//b,(k+1)*GRID//b) for b in (4,8) for k in range(b)] for j in range(len(FIELDS))]
    for a,b in combinations(coarse,2):
        for pair in product(a,b):
            yield label(pair),pair


def label(rule):
    fields = (*FIELDS,"exterior_span")
    return "+".join(f"{fields[w.field]}-{w.low}-{w.high}" for w in rule)


def accepts(name, rule, values, span):
    if name == "parent":
        return False
    if name == "whole-band":
        return True
    for window in rule:
        if window.field == EXTERIOR:
            value = (span-6.5)/.5
        elif values is None:
            return False
        else:
            value = values[window.field]
        if not window.accepts(value):
            return False
    return True
