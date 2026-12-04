import math
import unittest

from experiments.affine_finish import LOCKED_RULE, run_locked, solver
from experiments.gate_correction import run_locked as run_parent


class FinishTests(unittest.TestCase):
    def test_symmetric_apex_and_asymmetric_lines(self):
        for optimum in (-.25, .25):
            for left, right in ((2.,2.), (3.,7.)):
                xs = (-2., -1., 0., 1., 2.)
                values = {x: max(left*(optimum-x), right*(x-optimum)) for x in xs}
                shape = solver.valley(values, (-3.,3.), 256)
                self.assertAlmostEqual(shape.lines, optimum)
                if left == right:
                    self.assertAlmostEqual(shape.symmetric, optimum)
                transformed = {3.*x-10.: 4.*v+8. for x,v in values.items()}
                other = solver.valley(transformed, (-19.,-1.), 256)
                self.assertAlmostEqual(other.lines, 3.*optimum-10.)
                self.assertAlmostEqual(other.one, shape.one)

    def test_real_cost_and_unchanged_prefix(self):
        objective = lambda x: abs(x-.721)
        def logged(fn):
            calls = []
            def objective_log(x):
                y = objective(x)
                calls.append((x,y))
                return y
            return fn(objective_log, (-16.,16.), 256, capture=True), calls
        old, op = logged(run_parent)
        new, np = logged(run_locked)
        self.assertEqual(op[:-1], np[:-1])
        self.assertTrue(new["replaced"])
        self.assertEqual((len(np),new["physical"],new["observations"], new["fun"]), (256,256,np,0.))
        self.assertEqual((new["decision"]["native"],new["decision"]["parent_decision_sha256"]),
                         (op[-1][0],old["decision_sha256"]))
        self.assertEqual(new,logged(run_locked)[0])

    def test_boundaries_plateaus_and_already_paid_predictions(self):
        for f in (lambda x: 5., lambda x: x):
            old = run_parent(f, (-3.,3.), 256)
            new = run_locked(f, (-3.,3.), 256)
            self.assertFalse(new["replaced"])
            self.assertEqual(old["evaluations_sha256"], new["evaluations_sha256"])
        shape = solver.Valley(-1.,0.,1.,0.,1.,1.,1.,.5)
        self.assertEqual(solver.coordinates(shape,{-1.:1.,0.:0.,1.:1.},.3)[2], .3)
        self.assertIsNone(solver.valley({-1.:2.,0.:1.,1.:1.,2.:2.},(-2.,2.),256))
        with self.assertRaises(ValueError):
            run_locked(lambda x: math.inf,(-1,1),50)

    def test_frozen_grid_and_lock(self):
        from experiments.affine_finish import study
        self.assertEqual(len(solver.RULES),676)
        self.assertEqual(study.load_lock(study.c.RESULTS/"development/selection.json"),LOCKED_RULE)
