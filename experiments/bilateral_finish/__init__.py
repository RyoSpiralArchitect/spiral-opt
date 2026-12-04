"""Retain an already proposed V on bilateral exterior evidence before the veto returns to the parent."""
import hashlib
from types import FunctionType
from experiments import local_ripple as curvature
from experiments.affine_finish import solver as finish
from experiments.veto_finish import geometry as veto_geometry, lock as veto_lock
from experiments.bilateral_finish import geometry, lock

LOCKED_RULE="bilateral-"+lock.RULE_ID


def run_locked(fun,bounds,budget,capture=False):
    points=None
    evidence=dict(veto_selection_sha256=veto_lock.SELECTION_SHA256,selection_sha256=lock.SELECTION_SHA256,
                  curvature_pick=None,veto_features=None,veto_requested=False,bilateral_features=None,retain_v=False)
    def valley(paid,interval,calls):
        nonlocal points
        shape=curvature.valley(paid,interval,calls)
        if shape and shape.local_atom_mask:
            points=paid
        return shape

    def choose(rule,shape,offers,native):
        v=curvature.choose(rule,shape,offers,native)
        evidence["curvature_pick"]=v
        if points is None or v==native:
            return v
        values=veto_geometry.features(points,native,v)
        veto=veto_geometry.accepts(veto_lock.TERMS,values)
        evidence.update(veto_features=values,veto_requested=veto)
        if not veto:
            return v
        flanks=geometry.evidence(points,v)
        retain=geometry.retains(lock.RULE,flanks)
        evidence.update(bilateral_features=flanks,retain_v=retain)
        return v if retain else native

    entry=finish.run_rule
    env=dict(entry.__globals__,valley=valley,choose=choose,RULES={LOCKED_RULE:True})
    run=FunctionType(entry.__code__,env,entry.__name__,entry.__defaults__)
    result=run(LOCKED_RULE,fun,bounds,budget,capture)
    decision=dict(result["decision"],final_offer=evidence)
    choice=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+finish.canonical(decision)).digest()
    trace=hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+bytes.fromhex(result["evaluations_sha256"])+choice)
    return dict(result,decision=decision,decision_sha256=choice.hex(),trace_sha256=trace.hexdigest())
