from dataclasses import replace
import hashlib
import unittest

from experiments import affine_finish, flank_gate, gate_correction
from experiments.flank_gate import solver, study


class FlankGateTests(unittest.TestCase):
    def test_exact_linear_wings_and_affine_invariance(self):
        xs = (-4.,-2.,-1.,0.,1.,2.,4.)
        pts = {x:abs(x-.25) for x in xs}
        shape = solver.valley(pts,(-8.,8.),256)
        self.assertEqual((shape.symmetric,shape.anywhere,shape.chain,shape.exterior),(.25,1.,1.,1.))
        moved = solver.valley({2*x+4.:4*y-8. for x,y in pts.items()},(-12.,20.),256)
        self.assertEqual(moved.symmetric,4.5)
        for field in solver.GEOMETRY:
            self.assertAlmostEqual(getattr(moved,field),getattr(shape,field))
        reflected = solver.valley({-x:y for x,y in pts.items()},(-8.,8.),256)
        self.assertEqual(reflected.symmetric,-.25)
        for field in solver.GEOMETRY:
            self.assertAlmostEqual(getattr(reflected,field),getattr(shape,field))

    def test_frozen_thresholds_boolean_arms_and_missing_valley(self):
        rule = solver.parse(flank_gate.LOCKED_RULE)
        shape = solver.valley({-1.:2.,0.:0.,1.:1.},(-2.,2.),256)
        self.assertEqual((shape.across, shape.anywhere,shape.outer_strength),(0.,0.,0.))
        threshold = 1.-2.**-16
        sample = replace(shape,anywhere=threshold,across=1.,outer_strength=1.)
        self.assertTrue(solver.accepts(rule,sample))
        self.assertFalse(solver.accepts(rule,replace(sample,anywhere=threshold-1e-14)))
        sample = replace(shape,anywhere=.5,across=.75,outer_strength=.49)
        self.assertTrue(solver.accepts(rule,sample))
        self.assertFalse(solver.accepts(rule,replace(sample,outer_strength=.490001)))
        self.assertFalse(solver.accepts(rule,replace(sample,across=.750001)))
        self.assertFalse(solver.accepts(rule,None))
        self.assertEqual(study.load_lock(study.RESULTS/"selection/selection.json"),flank_gate.LOCKED_RULE)

    def test_public_physical_fork_and_trace(self):
        observations = []
        def measured(f):
            observations.clear()
            def pay(x):
                y = abs(x-.721)
                observations.append((x,y))
                return y
            return f(pay,(-16,16),256,capture=True), list(observations)
        gate, called = measured(flank_gate.run_locked)
        v, vpaid = measured(affine_finish.run_locked)
        parent, ppaid = measured(gate_correction.run_locked)
        self.assertEqual((len(called),gate["observations"],gate["fun"]),(256,called,0.))
        self.assertEqual(called,vpaid)
        self.assertEqual(called[:-1],ppaid[:-1])
        self.assertEqual(gate["decision"]["parent_decision_sha256"],parent["decision_sha256"])
        self.assertEqual(gate["trace_sha256"],measured(flank_gate.run_locked)[0]["trace_sha256"])
        packed = b"".join(solver.finish.PAIR.pack(*xy) for xy in called)
        self.assertEqual(hashlib.sha256(packed).hexdigest(),gate["evaluations_sha256"])
        self.assertNotEqual(gate["decision_sha256"],v["decision_sha256"])
        for objective in (lambda x:1.,lambda x:x):
            gate=flank_gate.run_locked(objective,(-4,4),256)
            self.assertIsNone(gate["decision"]["valley"])
            self.assertEqual(gate["evaluations_sha256"],gate_correction.run_locked(objective,(-4,4),256)["evaluations_sha256"])
