"""Last-call plateau protection for the frozen bilateral V policy."""
import hashlib
from types import FunctionType
from experiments import bilateral_finish as bilateral, local_ripple as curvature
from experiments.affine_finish import solver as finish
from experiments.plateau_finish import geometry, lock

LOCKED_RULE="plateau-"+lock.RULE_ID


def run_locked(fun,bounds,budget,capture=False):
    points=None
    evidence=dict(selection_sha256=lock.SELECTION_SHA256,bilateral_selection_sha256=bilateral.lock.SELECTION_SHA256,
                  curvature_pick=None,veto_requested=False,bilateral_protected=False,plateau_features=None,plateau_protected=False)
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
        veto=bilateral.veto_geometry.accepts(bilateral.veto_lock.TERMS,bilateral.veto_geometry.features(points,native,v))
        evidence["veto_requested"]=veto
        if not veto:
            return v
        kept=bilateral.geometry.retains(bilateral.lock.RULE,bilateral.geometry.evidence(points,v))
        evidence["bilateral_protected"]=kept
        if kept:
            return v
        values=geometry.features(points,v)
        protect=geometry.accepts(lock.RULE,values)
        evidence.update(plateau_features=values,plateau_protected=protect)
        return v if protect else native

    entry=finish.run_rule
    env=dict(entry.__globals__,valley=valley,choose=choose,RULES={LOCKED_RULE:True})
    run=FunctionType(entry.__code__,env,entry.__name__,entry.__defaults__)
    result=run(LOCKED_RULE,fun,bounds,budget,capture)
    decision=dict(result["decision"],final_offer=evidence)
    choice=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+finish.canonical(decision)).digest()
    trace=hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+bytes.fromhex(result["evaluations_sha256"])+choice)
    return dict(result,decision=decision,decision_sha256=choice.hex(),trace_sha256=trace.hexdigest())
