"""An opt-in last-call refinement of offset rule 2007."""
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

from experiments import offset_v as parent, phase_slope
from experiments.affine_finish import solver as finish
from experiments.outer_v import design

HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"
FEATURES = ("pre_left","pre_right","left","right","outer_left","outer_right",
            "cap","bend","cross","asymmetry","raw","scaled")


@lru_cache(maxsize=1)
def _levels():
    return json.loads((parent.RESULTS/"calibration.json").read_text())["modes"]


def features(paid,bounds,obs):
    """Use the first 255 observations only. An outer slope is signed going away from the low."""
    if len(paid)!=255 or not parent.design.RULES[84].accepts(obs,None):
        return None
    samples = dict(paid)
    x,y = paid[-1]
    if len(samples)!=255:
        return None
    xs = sorted(samples)
    j = xs.index(x)
    if j<2 or j+2>=len(xs):
        return None
    def slope(a,b):
        return (samples[b]-samples[a])/abs(b-a)
    near = min(xs[j-1],xs[j+1],key=lambda t:(samples[t],t))
    if near==xs[j-1]:
        pre_left,pre_right = slope(near,xs[j-2]),slope(near,xs[j+1])
    else:
        pre_left,pre_right = slope(near,xs[j-1]),slope(near,xs[j+2])
    left,right = slope(x,xs[j-1]),slope(x,xs[j+1])
    outer_left,outer_right = slope(xs[j-1],xs[j-2]),slope(xs[j+1],xs[j+2])
    a,b,A,B = ((left,right,outer_left,outer_right) if left>=right else
               (right,left,outer_right,outer_left))
    if min(a,b,pre_left,pre_right,obs["raw"])<=0:
        return None
    if pre_left==pre_right or left==right:
        turn = "tie"
    else:
        turn = "flip" if (pre_left>pre_right)!=(left>right) else "same"
    pre_raw = max(pre_left,pre_right)*(bounds[1]-bounds[0])
    pre_scaled = pre_raw/obs["raw"]*obs["scaled"]
    def error(kind,value):
        return min(abs(value/z-1) for z in _levels()[kind])
    f = dict(pre_left=pre_left,pre_right=pre_right,left=left,right=right,
             outer_left=outer_left,outer_right=outer_right,cap=abs(A/a),bend=(B-b)/a,
             cross=abs(B/a-1.),asymmetry=(a-b)/a,raw=error("raw",pre_raw),scaled=error("scaled",pre_scaled))
    return dict(turn=turn,**f) if all(map(math.isfinite,f.values())) else None


def resolve(rule):
    if rule=="parent":
        return 0
    if rule=="open":
        return 1
    if isinstance(rule,str):
        lock = json.loads((RESULTS/"selection.json").read_text())
        rule = lock["candidate"] if rule=="selected" else lock["controls"].get(rule)
    if type(rule) is not int or not 0<=rule<len(design.RULES):
        raise ValueError("unregistered outer-flank rule")
    return rule


def run(rule,fun,bounds,budget=256,phase=.125,capture=False):
    """Intercept the parent's last proposal before the objective sees it."""
    rule = resolve(rule)
    bounds = tuple(map(float,bounds))
    paid = []
    def pay(x):
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("finite objective required")
        paid.append((x,y))
        return y

    class Planned(Exception):
        pass

    def request(x):
        if len(paid)==255:
            raise Planned(x)
        return pay(x)

    try:
        parent.run(2007,request,bounds,budget,phase)
    except Planned as last:
        planned = last.args[0]
    else:
        raise RuntimeError("parent did not propose a final query")
    points = dict(paid)
    valley = phase_slope.local_ripple.valley(points,bounds,256)
    offers = finish.coordinates(valley,points,planned)
    vertex = offers[finish.ACTIONS.index(("symmetric",1.))]
    obs = parent.observe(paid,bounds) if valley and valley.use_v and vertex!=planned else None
    f = features(paid,bounds,obs)
    changed = design.accept(rule,f)
    # A caller editing a receipt must not change a frozen rule or the shared calibration.
    decision = dict(rule=rule,parent=2007,policy=vars(design.RULES[rule]).copy() if rule else None,
                    levels={k:v.copy() for k,v in _levels().items()} if f else None,
                    bounds=bounds,budget=budget,phase=phase,
                    planned=planned,vertex=vertex,offset=obs,features=f,changed=changed,
                    final_point=vertex if changed else planned)
    pay(decision["final_point"])
    ev = sha256(b"".join(finish.PAIR.pack(*p) for p in paid)).digest()
    dec = sha256(finish.canonical(decision)).digest()
    x,y = min(paid,key=lambda p:p[1])
    out = dict(x=x,fun=y,logical=len(paid),physical=len(paid),decision=decision,
               evaluations_sha256=ev.hex(),decision_sha256=dec.hex(),
               trace_sha256=sha256(b"spiral-opt/outer-v/run/v1\0"+ev+dec).hexdigest())
    if capture:
        out["observations"] = paid
    return out


def minimize(fun,bounds,budget=256,phase=.125,capture=False):
    choice = json.loads((RESULTS/"adoption.json").read_text())["rule"]
    return run(choice,fun,bounds,budget,phase,capture)
