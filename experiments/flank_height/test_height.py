from dataclasses import replace
import unittest

from experiments import affine_finish, flank_height, gate_correction
from experiments.flank_height import solver, study, verify


class HeightTests(unittest.TestCase):
    def test_transformed_outer_height_and_absent_outer_points(self):
        samples={-3.:6.,-1.:2.,0.:0.,1.:1.,2.:4.,3.:8.}
        s=solver.valley(samples,(-4.,4.),256)
        self.assertEqual(s.edge_height,.75)
        moved={4*x+2:2*y-5 for x,y in samples.items()}
        other=solver.valley(moved,(-14.,18.),256)
        for k in verify.FEATURES:
            self.assertAlmostEqual(getattr(s,k),getattr(other,k))
        self.assertEqual(solver.valley({-1.:2.,0.:0.,1.:1.},(-2.,2.),256).edge_height,0.)
        self.assertIsNone(solver.valley({-1.:1.,0.:1.,1.:1.},(-2.,2.),256))
        extra=verify.observed_features(samples.items(),(-4.,4.),256)
        for k in verify.FEATURES:
            self.assertAlmostEqual(getattr(s,k),extra[k])

    def test_thresholds_and_public_physical_arms(self):
        name=study.load_lock(study.RESULTS/"selection/selection.json")
        rules=solver.parse(name)
        init=solver.valley({-1.:2.,0.:0.,1.:1.},(-2.,2.),256)
        def allows(h,s,r,a):
            return solver.prior.accepts(rules,replace(init,edge_height=h,outer_strength=s,radius=r,across=a))
        self.assertTrue(allows(.97,.75,.1,.2))
        self.assertFalse(allows(.97000001,.75,.1,.2))
        self.assertTrue(allows(1.,1.,.45,.8))
        self.assertFalse(allows(1.,1.,.45,.7999))
        for f in (lambda x:abs(x-.721),lambda x:x,lambda x:5.):
            def run(engine):
                paid=[]
                def objective(x):
                    y=f(x);paid.append((x,y));return y
                return engine.run_locked(objective,(-16,16),256,capture=True),paid
            r,paid=run(flank_height);_,p=run(gate_correction);_,v=run(affine_finish)
            self.assertEqual(paid[:-1],p[:-1]);self.assertEqual(paid[:-1],v[:-1])
            self.assertIn(paid,(p,v))
            self.assertEqual((r["observations"],r["physical"],len(paid)),(paid,256,256))
            self.assertEqual(r["decision_sha256"],run(flank_height)[0]["decision_sha256"])
