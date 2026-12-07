"""Choose the last of 256 real evaluations from a background-anchored slope crossing."""
import hashlib
import json
import math
from pathlib import Path

from experiments import flank_reopen as parent
from experiments.affine_finish import solver as finish
from experiments.background_crossing import design, geometry, guards

HERE=Path(__file__).resolve().parent


def locked():
    return json.loads((HERE/"results/guard-selection.json").read_text())["candidate"]


def describe(points,bounds,native):
    previous=parent.route(points,bounds,native)
    old=previous["offer"]
    use_v=previous["parent_v"] or parent.design.RULES[119].choose(previous["status"],previous["bits"])
    incumbent=old["vertex"] if use_v else native
    eligible=previous["status"]==4 and not use_v
    choices=geometry.proposals(points,native,old["vertex"]) if eligible else ()
    proof=guards.features(points,old["vertex"],choices[0],previous["geometry"]) if eligible else ()
    return dict(guard=proof,previous=previous,incumbent=incumbent,incumbent_v=use_v,eligible=eligible,models=choices)


def coordinate(rule,decision):
    if rule and decision["eligible"]:
        if isinstance(rule,guards.Guard):
            if not guards.supports(rule,decision["guard"]): return decision["incumbent"]
            window,points=decision["models"][0]
        else:
            window,points=decision["models"][rule.side*3+rule.ladder]
        if window<=rule.window:
            return points[rule.point]
    return decision["incumbent"]


def run(rule,fun,bounds,budget=256,phase=.125,capture=False):
    if rule=="selected": rule=locked()
    if rule=="diagnostic": rule=json.loads((HERE/"results/guard-selection.json").read_text())["diagnostic"]
    if rule=="parent": rule=0
    if type(rule) is not int or not 0<=rule<len(design.RULES)+len(guards.RULES)-1:
        raise ValueError("unknown crossing rule")
    if type(budget) is not int or budget!=256 or phase*8 not in design.parent.previous.TICKS:
        raise ValueError("expected a registered scout phase and 256 evaluations")
    bounds=tuple(map(float,bounds))
    paid=[]
    def pay(x):
        y=float(fun(x))
        if not math.isfinite(y): raise ValueError("finite objective required")
        paid.append((x,y))
        return y
    def prefix(x):
        if len(paid)==255: raise finish._LastOffer(x)
        return pay(x)
    choice=dict(rule=rule,phase=phase,bounds=bounds,budget=budget)
    try:
        parent.phase_slope.phase_native(phase*4)(parent.LOCKED_RULE,prefix,bounds,budget)
    except finish._LastOffer as last:
        d=describe(dict(paid),bounds,last.args[0])
        policy=design.RULES[rule] if rule<len(design.RULES) else guards.RULES[rule-(len(design.RULES)-1)]
        x=coordinate(policy,d)
        choice.update(d,final_point=x)
        pay(x)
    trace=b"".join(finish.PAIR.pack(x,y) for x,y in paid)
    evaluations=hashlib.sha256(trace).digest()
    decision=hashlib.sha256(finish.canonical(choice)).digest()
    x,y=min(paid,key=lambda pair:pair[1])
    result=dict(x=x,fun=y,physical=len(paid),logical=len(paid),decision=choice,
                evaluations_sha256=evaluations.hex(),decision_sha256=decision.hex(),
                trace_sha256=hashlib.sha256(b"spiral-opt/background-crossing/run/v1\0"+evaluations+decision).hexdigest())
    if capture: result["observations"]=paid
    return result


def minimize(fun,bounds,budget=256,phase=.125,capture=False):
    adoption=json.loads((HERE/"results/adoption.json").read_text())
    return run(adoption["rule"],fun,bounds,budget,phase,capture)
