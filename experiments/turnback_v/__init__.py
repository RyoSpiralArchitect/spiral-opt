"""Only the last paid coordinate can change after a coincident V on call 255."""
import hashlib
import json
import math
from pathlib import Path

from experiments import flank_reopen as parent
from experiments.affine_finish import solver as finish
from experiments.measured_v import geometry
from experiments.turnback_v import contrast, design

HERE = Path(__file__).resolve().parent


def evidence(paid, bounds, old, planned):
    """Return a finite response and the four nested shape flags, or no switch."""
    offer = old["offer"]
    if not offer["curvature"] or offer["vertex"] == planned:
        return None
    prefix, (x, y) = paid[:254], paid[254]
    g = geometry.offer(prefix, bounds, math.nan)
    if not g or g["probe"] != x or y >= min(g["predicted"], g["y"]):
        return None
    response = (y - g["predicted"]) / g["drop"]
    if not math.isfinite(response) or response >= 0:
        return None
    flags = 1
    if g["mask"] & 8:
        flags |= 2
        points = dict(prefix)
        xs = sorted(points)
        i = xs.index(g["bottom"])
        side = -1 if xs[i] - xs[i-1] >= xs[i+1] - xs[i] else 1
        high = points[xs[i-2]]
        def extends(sign):
            return 0 <= i + 5*sign < len(xs) and all(points[xs[i+k*sign]] == high for k in (4,5))
        if extends(side):
            flags |= 4
            if extends(-side):
                flags |= 8
    return dict(response=response, flags=flags, predicted=g["predicted"], drop=g["drop"])


def run(rule, fun, bounds, budget=256, phase=.125, capture=False):
    if rule in ("parent", "negative"):
        rule = int(rule == "negative")
    if rule == "response":
        rule = contrast.BASE
    if rule in ("selected", "diagnostic"):
        selection = json.loads((HERE/"results/guard-selection.json").read_text())
        rule = selection["diagnostic" if rule == "diagnostic" else "candidate"]
    if type(rule) is not int or not 0 <= rule < contrast.FIRST + len(contrast.GUARDS):
        raise ValueError("unknown turnback rule")
    bounds = tuple(map(float, bounds))
    paid = []
    decision = dict(rule=rule, budget=budget, phase=phase, bounds=bounds)

    def pay(x):
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("finite objective required")
        paid.append((x, y))
        return y

    def query(x):
        if len(paid) == 255:
            # Recover the same native proposal and curvature decision before paying the last call.
            raise finish._LastOffer(x)
        return pay(x)

    if type(budget) is not int or budget != 256 or phase*8 not in parent.design.previous.TICKS:
        raise ValueError("choose a registered scout phase and budget 256")
    try:
        parent.phase_slope.phase_native(phase*4)(parent.LOCKED_RULE, query, bounds, budget)
    except finish._LastOffer as last:
        old = parent.route(dict(paid), bounds, last.args[0])
        extra = parent.design.RULES[119].choose(old["status"], old["bits"])
        v = old["offer"]["vertex"]
        planned = v if old["parent_v"] or extra else last.args[0]
        g = evidence(paid, bounds, old, planned)
        if g is not None:
            g["contrast"] = contrast.value(paid)
        use = g is not None and contrast.accepts(rule, g["response"], g["flags"], g["contrast"])
        decision.update(previous=old, extra=extra, planned=planned, evidence=g,
                        changed=use, final_point=v if use else planned)
        pay(decision["final_point"])
    if len(paid) != 256:
        raise RuntimeError("unexpected parent budget")
    trace = b"".join(finish.PAIR.pack(*p) for p in paid)
    ev = hashlib.sha256(trace).digest()
    dec = hashlib.sha256(finish.canonical(decision)).digest()
    x, y = min(paid, key=lambda p:p[1])
    out = dict(x=x, fun=y, physical=len(paid), logical=len(paid), decision=decision,
               evaluations_sha256=ev.hex(), decision_sha256=dec.hex(),
               trace_sha256=hashlib.sha256(b"spiral-opt/turnback-v/run/v1\0" + ev + dec).hexdigest())
    if capture:
        out["observations"] = paid
    return out


def minimize(fun, bounds, budget=256, phase=.125, capture=False):
    rule = json.loads((HERE/"results/adoption.json").read_text())["rule"]
    return run(rule, fun, bounds, budget, phase, capture)
