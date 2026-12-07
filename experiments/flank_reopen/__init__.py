"""Reconsider a vetoed final V from the first 255 paid observations."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

from experiments import phase_slope, plateau_finish, short_flank
from experiments.affine_finish import solver as finish
from experiments.gate_correction import LOCKED_RULE
from experiments.valley_scale import rules as valley, shoulder
from experiments.flank_reopen import design

HERE = Path(__file__).resolve().parent


def evidence(points, vertex):
    """Encode the 19 frozen observation tests; bit zero is the unconditional control."""
    xs=sorted(points)
    i=min(range(len(xs)), key=lambda j:points[xs[j]])
    if i<3 or i+3>=len(xs):
        return 1
    try:
        f,apex=valley.features(points,vertex)
        if not all(math.isfinite(x) for x in (*f,apex)):
            return 1
        wing=shoulder.features(points,apex)
    except (ArithmeticError,ValueError):
        return 1
    basin_reference=valley.selection()["calibration"]["basin"]
    bits=1
    for k,tol in enumerate(design.TOLERANCES):
        basin=f[4]!=valley.MISSING_BASIN and abs(f[4]-basin_reference)<=tol
        left,right=wing[k]<=tol,wing[6+k]<=tol
        one=left or right
        tests=(f[3]<=tol,basin,one,left and right,basin or one,basin and one)
        for j,ok in enumerate(tests):
            bits |= int(ok) << (1+3*j+k)
    return bits


def route(points,bounds,native):
    d=phase_slope.describe(points,bounds,native)
    closed=(d["curvature"] and d["veto"] and not d["bilateral"] and not d["exterior"]
            and not d["eligible"] and d["native"]!=d["vertex"])
    flags=int(d["exterior"]) | int(d["eligible"])<<1 | int(d["fine_add"])<<2 | int(d["raw_add"])<<3
    bits=evidence(points,d["vertex"]) if closed or d["eligible"] else 0
    previous=bool(d["exterior"] or (d["eligible"] and bits & (1<<13)))
    status=255
    geometry=()
    if closed:
        feature_rows=plateau_finish.geometry.features(points,d["vertex"])
        p=short_flank.geometry.profile(points,d["vertex"],feature_rows)
        status=p.status
        if status not in design.STATUSES:
            raise ValueError("inconsistent closed flank")
        two=p.runs[1][:2] if status==4 else (-1.,-1.)
        geometry=(p.long_span,p.short_span,p.long_slope,p.short_slope,*two)
    return dict(offer=d,flags=flags,status=status,bits=bits,parent_v=previous,geometry=geometry)


@lru_cache(maxsize=1)
def selected():
    lock=json.loads((HERE/"results/selection.json").read_text())
    return int(lock["winner"])


def run(rule,fun,bounds,budget=256,phase=.125,capture=False):
    if type(budget) is not int or budget!=256 or phase*8 not in design.previous.TICKS:
        raise ValueError("choose a registered scout phase and budget 256")
    if rule=="selected": rule=selected()
    if rule=="parent": rule=0
    if type(rule) is not int or not 0<=rule<len(design.RULES):
        raise ValueError("unknown flank rule")
    bounds=tuple(map(float,bounds))
    paid=[]
    def pay(x):
        y=float(fun(x))
        if not math.isfinite(y): raise ValueError("finite objective required")
        paid.append((x,y))
        return y
    def ask(x):
        if len(paid)==255: raise finish._LastOffer(x)
        return pay(x)
    info=dict(rule=rule,phase=phase,budget=budget,bounds=bounds)
    try:
        phase_slope.phase_native(phase*4)(LOCKED_RULE,ask,bounds,budget)
    except finish._LastOffer as last:
        d=route(dict(paid),bounds,last.args[0])
        extra=design.RULES[rule].choose(d["status"],d["bits"])
        use=d["parent_v"] or extra
        info.update(d,extra=extra,use_v=use)
        pay(d["offer"]["vertex"] if use else d["offer"]["native"])
    trace=b"".join(finish.PAIR.pack(*p) for p in paid)
    ev=hashlib.sha256(trace).digest()
    choice=hashlib.sha256(finish.canonical(info)).digest()
    x,y=min(paid,key=lambda p:p[1])
    result=dict(x=x,fun=y,physical=len(paid),logical=len(paid),decision=info,
                evaluations_sha256=ev.hex(),decision_sha256=choice.hex(),
                trace_sha256=hashlib.sha256(b"spiral-opt/flank-reopen/run/v1\0"+ev+choice).hexdigest())
    if capture: result["observations"]=paid
    return result


def minimize(fun,bounds,budget=256,phase=.125,capture=False):
    """Use the published adoption decision for this experimental 256-call solver."""
    adoption=json.loads((HERE/"results/adoption.json").read_text())
    return run(adoption["rule"],fun,bounds,budget,phase,capture)
