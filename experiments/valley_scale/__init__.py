"""Use a frozen valley-scale branch for the last of 256 paid objective calls."""
import hashlib
import json
import math
from pathlib import Path
from experiments import phase_slope
from experiments.affine_finish import solver as finish
from experiments.gate_correction import LOCKED_RULE
from experiments.valley_scale import anchors, design, rules, shoulder


def run(mode, fun, bounds, budget=256, phase=.125, capture=False):
    if type(budget) is not int or budget != 256 or phase*8 not in design.TICKS:
        raise ValueError("choose a registered grid phase and a budget of 256")
    control = mode in ("native", "v", "exterior", "raw")
    use_anchor = mode == "anchor" or mode.startswith("anchor_")
    use_shoulder = mode in ("shoulder", "integrated")
    anchor_rule = anchors.locked(mode) if use_anchor else None
    shoulder_rule, integrate = shoulder.locked() if use_shoulder else (None, False)
    if mode == "integrated":
        rule, calibration = rules.locked("selected")
    else:
        rule, calibration = (None, None) if control or use_anchor or use_shoulder else rules.locked(mode)
    bounds = tuple(map(float, bounds))
    paid = []
    def pay(x):
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("finite objective required")
        paid.append((x,y))
        return y
    def ask(x):
        if len(paid) == 255:
            raise finish._LastOffer(x)
        return pay(x)

    decision = dict(mode=mode, phase=phase, bounds=bounds, rule=rule.__dict__ if rule else None,
                    calibration=calibration, budget=budget)
    if use_anchor:
        decision["anchor_rule"] = anchor_rule
    if use_shoulder:
        decision.update(shoulder_rule=shoulder_rule, integrate=integrate)
    try:
        phase_slope.phase_native(phase*4)(LOCKED_RULE, ask, bounds, budget)
    except finish._LastOffer as offer:
        points = dict(paid)
        d = phase_slope.describe(points, bounds, offer.args[0])
        feats, apex = rules.features(points, d["vertex"]) if d["eligible"] else (None, None)
        extra = bool(rule and feats and rule.accepts(feats, calibration))
        if use_anchor and feats:
            values = anchors.features(points, apex)
            decision["anchor_errors"] = values
            extra = bool(anchors.accepts(anchor_rule, values))
        if use_shoulder and feats:
            errors = shoulder.features(points, apex)
            decision["shoulder_errors"] = errors
            use = bool(shoulder.accepts(shoulder_rule, errors))
            extra = use if mode=="shoulder" else extra or (integrate and use)
        use_v = mode == "v" or (mode != "native" and d["exterior"]) or extra or (mode == "raw" and d["raw_add"])
        decision.update(offer=d, features=feats, predicted_floor=apex, extra=extra, use_v=use_v)
        pay(d["vertex"] if use_v else d["native"])
    data = b"".join(finish.PAIR.pack(*pt) for pt in paid)
    h = hashlib.sha256(data).digest()
    choice = hashlib.sha256(finish.canonical(decision)).digest()
    x, y = min(paid, key=lambda point: point[1])
    result = dict(x=x, fun=y, physical=len(paid), logical=len(paid), decision=decision,
                  evaluations_sha256=h.hex(), decision_sha256=choice.hex(),
                  trace_sha256=hashlib.sha256(b"spiral-opt/valley-scale/run/v1\0"+h+choice).hexdigest())
    if capture:
        result["observations"] = paid
    return result


def minimize(fun, bounds, budget=256, phase=.125, capture=False):
    """Run the policy that passed the two prospectively tested panels at this budget."""
    outcome = json.loads(Path(__file__).with_name("results").joinpath("adoption.json").read_text())
    return run(outcome["policy"], fun, bounds, budget, phase, capture)
