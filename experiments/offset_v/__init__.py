"""An observation at a different location can still inform the final call."""
import hashlib
import json
import math
from pathlib import Path

from experiments import turnback_v as incumbent
from experiments.affine_finish import solver as finish
from experiments.measured_v import geometry
from experiments.offset_v import design

HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"


def observe(paid, bounds):
    """Return observation-only features, including fits on both sides of the predicted point."""
    pre = paid[:254]
    x,y = paid[254]
    g = geometry.offer(pre,bounds,math.nan)
    if not g or g["probe"] == x:
        return None
    samples = dict(pre)
    xs = sorted(samples)
    j = xs.index(g["bottom"])
    lo,hi = xs[j-1],xs[j+1]
    if not lo < x < hi or x in samples:
        return None
    high = max(samples.values())
    samples[x] = y
    xs = sorted(samples)
    ys = [samples[k] for k in xs]
    i = min(range(len(xs)),key=ys.__getitem__)
    steep = max((ys[i-1]-ys[i])/(xs[i]-xs[i-1]),(ys[i+1]-ys[i])/(xs[i+1]-xs[i]))
    if not steep>0. or not math.isfinite(steep):
        return None
    alt = math.inf
    for k in range(1,len(xs)-1):
        if abs(k-i)<4 or not ys[k]<min(ys[k-1],ys[k+1]):
            continue
        dl,dr = xs[k]-xs[k-1],xs[k+1]-xs[k]
        a,c = (ys[k-1]-ys[k])/dl,(ys[k+1]-ys[k])/dr
        curve = (a+c)/(dl+dr)
        gradient = c-curve*dr
        step = -.5*gradient/curve if curve>0 else math.inf
        floor = ys[k]+.5*gradient*step if -dl<step<dr else ys[k]
        alt = min(alt,floor)
    predicted = g["predicted"]+g["steep"]*abs(x-g["probe"])
    raw = steep*(bounds[1]-bounds[0])
    top = max(high,y)
    scaled = raw/(top-alt) if top>alt else 0.
    obs = dict(improved=y<g["y"],distance=abs(x-g["probe"])/(hi-lo),
               error=abs(y-predicted)/(high-g["y"]),local=abs(steep/g["steep"]-1.),
               raw=raw,scaled=scaled if math.isfinite(scaled) else 0.)
    return obs if all(map(math.isfinite,obs.values())) else None


def resolve(rule):
    if rule == "parent":
        return 0
    if rule == "open":
        return design.ALL
    if isinstance(rule,str) and rule in ("selected","diagnostic","uncalibrated","scaled","improved","unimproved","no_slope","no_limits"):
        lock = json.loads((RESULTS/"selection.json").read_text())
        rule = lock["candidate"] if rule=="selected" else lock["controls"][rule]
    if type(rule) is not int or not 0<=rule<len(design.RULES):
        raise ValueError("unknown offset rule")
    return rule


def run(rule, fun, bounds, budget=256, phase=.125, capture=False):
    """Spend exactly the same 255 calls as rule 1478 before deciding how to spend the last one."""
    return _solve(rule,fun,bounds,budget,phase,capture,None)


def _solve(rule, fun, bounds, budget, phase, capture, modes):
    rule = resolve(rule)
    parent = incumbent.parent
    if type(budget) is not int or budget != 256 or phase*8 not in parent.design.previous.TICKS:
        raise ValueError("choose a registered scout phase and budget 256")
    policy = design.RULES[rule]
    if modes is None and policy and policy.kind not in ("none","local"):
        modes = json.loads((RESULTS/"calibration.json").read_text())["modes"]
    bounds = tuple(map(float,bounds))
    paid = []
    decision = dict(rule=rule,policy=vars(policy) if policy else None,modes=modes,
                    bounds=bounds,budget=budget,phase=phase)

    def pay(x):
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("finite objective required")
        paid.append((x,y))
        return y

    def query(x):
        if len(paid)==255:
            raise finish._LastOffer(x)
        return pay(x)

    try:
        parent.phase_slope.phase_native(phase*4)(parent.LOCKED_RULE,query,bounds,budget)
    except finish._LastOffer as last:
        old = parent.route(dict(paid),bounds,last.args[0])
        extra = parent.design.RULES[119].choose(old["status"],old["bits"])
        v = old["offer"]["vertex"]
        planned = v if old["parent_v"] or extra else last.args[0]
        g = incumbent.evidence(paid,bounds,old,planned)
        if g is not None:
            g["contrast"] = incumbent.contrast.value(paid)
        inherited = g is not None and incumbent.contrast.accepts(1478,g["response"],g["flags"],g["contrast"])
        if inherited:
            planned = v
        obs = observe(paid,bounds) if old["offer"]["curvature"] and v!=planned else None
        use = policy is not None and policy.accepts(obs,modes)
        decision.update(previous=old,extra=extra,coincident=g,inherited=inherited,planned=planned,
                        evidence=obs,changed=use,final_point=v if use else planned)
        pay(decision["final_point"])
    if len(paid)!=256:
        raise RuntimeError("unexpected parent budget")
    ev = hashlib.sha256(b"".join(finish.PAIR.pack(*p) for p in paid)).digest()
    dec = hashlib.sha256(finish.canonical(decision)).digest()
    x,y = min(paid,key=lambda p:p[1])
    out = dict(x=x,fun=y,logical=len(paid),physical=len(paid),decision=decision,
               evaluations_sha256=ev.hex(),decision_sha256=dec.hex(),
               trace_sha256=hashlib.sha256(b"spiral-opt/offset-v/run/v1\0"+ev+dec).hexdigest())
    if capture:
        out["observations"] = paid
    return out


def minimize(fun,bounds,budget=256,phase=.125,capture=False):
    choice = json.loads((RESULTS/"adoption.json").read_text())["rule"]
    return run(choice,fun,bounds,budget,phase,capture)
