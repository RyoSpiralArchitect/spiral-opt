"""Reserve the last two real queries for a V probe and an observed-height correction."""
import hashlib
import json
import math
from pathlib import Path
from experiments import flank_reopen as parent
from experiments.affine_finish.solver import PAIR, canonical
from experiments.measured_v import design, geometry

HERE = Path(__file__).resolve().parent


class _Probe(Exception):
    pass


def run(rule, fun, bounds, budget=256, phase=.125, capture=False):
    if rule == "parent":
        rule = 0
    if rule in ("selected", "diagnostic", "return"):
        selection = json.loads((HERE/"results/selection.json").read_text())
        rule = selection[{"selected":"candidate", "diagnostic":"diagnostic", "return":"return_control"}[rule]]
    if type(rule) is not int or not 0 <= rule < len(design.RULES):
        raise ValueError("unknown measured V rule")
    if type(budget) is not int or budget != 256:
        raise ValueError("this experiment requires a budget of 256")
    bounds = tuple(map(float, bounds))
    policy = design.RULES[rule]
    paid = []
    info = dict(rule=rule, phase=phase, budget=budget, bounds=bounds, reserved=False)
    def pay(x):
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("finite objective required")
        paid.append((x, y))
        return y
    def ask(x):
        if len(paid) == 254 and policy:
            g = geometry.offer(paid, bounds, x)
            info.update(planned=x, offer=g)
            if g and design.active(policy, g["mask"], g["distance"], g["balance"]):
                raise _Probe(g, x)
        return pay(x)
    try:
        old = parent.run(119, ask, bounds, budget=budget, phase=phase)
        info["parent_decision_sha256"] = old["decision_sha256"]
    except _Probe as request:
        g, x = request.args
        y = pay(g["probe"])
        end = geometry.correction(g, y, x)
        action = design.ACTIONS[policy[4]] if end["window"] <= policy[3] else "return"
        last = end[action] if action != "return" else x
        pay(last)
        info.update(reserved=True, probe_y=y, adjustment=end, final_point=last)
    trace = b"".join(PAIR.pack(x,y) for x,y in paid)
    ev = hashlib.sha256(trace).digest()
    dec = hashlib.sha256(canonical(info)).digest()
    x, y = min(paid, key=lambda pair:pair[1])
    out = dict(x=x, fun=y, physical=len(paid), logical=len(paid), decision=info,
               evaluations_sha256=ev.hex(), decision_sha256=dec.hex(),
               trace_sha256=hashlib.sha256(b"spiral-opt/measured-v/run/v1\0"+ev+dec).hexdigest())
    if capture:
        out["observations"] = paid
    return out


def minimize(fun, bounds, budget=256, phase=.125, capture=False):
    rule = json.loads((HERE/"results/adoption.json").read_text())["rule"]
    return run(rule, fun, bounds, budget, phase, capture)
