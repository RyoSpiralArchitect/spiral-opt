"""Fit the symmetric V from paid points and update its floor after a genuine probe."""
import math
from experiments.measured_v import design


def offer(observations, bounds, planned):
    points = dict(observations)
    xs = sorted(points)
    i = min(range(len(xs)), key=lambda j: points[xs[j]])
    if i < 3 or i + 3 >= len(xs):
        return None
    b = xs[i]
    y = points[b]
    high = max(points.values())
    scale = 1. if math.isfinite(high-y) else .5
    span = high*scale-y*scale
    l, r = xs[i-1], xs[i+1]
    dl, dr, w = b-l, r-b, r-l
    if not (span > 0 and y < min(points[l], points[r]) and math.isfinite(w)):
        return None
    hl = (points[l]*scale-y*scale)/span
    hr = (points[r]*scale-y*scale)/span
    sl, sr = hl*(dr/w), hr*(dl/w)
    if not max(sl, sr) > 0:
        return None
    left = sl >= sr
    v = b+.5*dr*(1.-sr/sl) if left else b-.5*dl*(1.-sl/sr)
    if not l < v < r or v in points or v == planned:
        return None
    ml, mr = (points[l]-y)/dl, (points[r]-y)/dr
    steep = max(ml, mr)
    drop = steep*abs(v-b)
    predicted = y-drop
    if not (steep > 0 and drop > 0 and all(map(math.isfinite, (ml, mr, drop, predicted)))):
        return None
    left_flat = points[xs[i-2]] == points[xs[i-3]] and points[xs[i-2]] > y
    right_flat = points[xs[i+2]] == points[xs[i+3]] and points[xs[i+2]] > y
    sign = -1 if left else 1
    inner, outer = xs[i+sign], xs[i+2*sign]
    outer_slope = (points[outer]-points[inner])/abs(outer-inner)
    error = abs(outer_slope/steep-1.)
    tight, loose = error <= 2.**-30, error <= 2.**-10
    both = left_flat and right_flat
    equal = both and points[xs[i-2]] == points[xs[i+2]]
    opp = right_flat if left else left_flat
    mask = sum(int(p)<<j for j, p in enumerate((True, left_flat or right_flat, both, equal, loose, tight,
                                                tight and opp, tight or equal)))
    outside = planned <= l or planned >= r
    distance = int(outside) + int(outside and abs(planned-b) >= (bounds[1]-bounds[0])/207.)
    ratio = min(ml, mr)/steep
    balance = int(ratio <= .25) + int(ratio <= .0625)
    return dict(bottom=b, y=y, probe=v, steep=steep, drop=drop, predicted=predicted,
                mask=mask, distance=distance, balance=balance)


def correction(g, measured, planned):
    b, y, v, m = (g[k] for k in ("bottom", "y", "probe", "steep"))
    response = (measured-g["predicted"])/g["drop"]
    floor = .5*g["predicted"]+.5*measured
    x = b+(1 if v>b else -1)*((y-floor)/m)
    valid = (0 < response <= 2 and floor < min(measured, y) and min(b, v) < x < max(b, v))
    band = next((i for i, cap in enumerate(design.WINDOWS) if valid and response <= cap), 4)
    half = v+.5*(x-v)
    # The open segment between bottom and probe contains no previously paid prefix point.
    half_ok = band < 4 and min(b, v) < half < max(b, v) and half != planned
    full_ok = band < 4 and x != planned
    return dict(window=band, half=half if half_ok else planned, full=x if full_ok else planned,
                half_ok=half_ok, full_ok=full_ok)
