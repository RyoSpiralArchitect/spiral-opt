import math
import unittest
from experiments.valley_scale import anchors, design, minimize, rules, run, shoulder

# Previously published straight-V witness, old A center 103953 on the −1/4 grid.
P=(5.343369630060762,-1.,-11.296408489750213,.8170775450154953,.12212401091286137,6.658546461585764,2.4547858471079915,0.,0.,0.,1.,0.,1.)


class ValleyScaleTests(unittest.TestCase):
    def test_paid_witness_and_replay(self):
        f=design.objective(P,0,.015,.4)
        callback=[]
        def measured(x):
            callback.append(x)
            return f(x)
        result=run("integrated",measured,(-16.,16.),phase=-.25,capture=True)
        parent=run("exterior",f,(-16.,16.),phase=-.25,capture=True)
        again=run("integrated",f,(-16.,16.),phase=-.25)
        self.assertEqual(len(callback),256)
        self.assertEqual(result["physical"],result["logical"])
        self.assertEqual(result["observations"][:-1],parent["observations"][:-1])
        self.assertNotEqual(result["observations"][-1],parent["observations"][-1])
        self.assertTrue(result["decision"]["extra"])
        self.assertLessEqual(result["fun"]+1,.001)
        self.assertGreater(parent["fun"]+1,.001)
        self.assertEqual(result["trace_sha256"],again["trace_sha256"])

    def test_missing_external_support_uses_the_parent(self):
        pts={float(x):abs(x-.2) for x in range(-5,6)}
        self.assertEqual(anchors.features(pts,0.),(2.,)*5)
        self.assertEqual(rules.features(pts,.2)[0][4],rules.MISSING_BASIN)
        self.assertFalse(shoulder.accepts(("one",0,1e-6),(2.,)*12))

    def test_three_slope_windows_and_fourth_point_support(self):
        points={i/8: min(1.-math.exp(-(i/8)**2),abs((i/8-4.)/.1)-1.) for i in range(-128,129)}
        values=shoulder.features(points,-1.)
        self.assertTrue(shoulder.accepts(("both",1,2.**-36),values))
        changed={3.-2.*x:2.+4.*y for x,y in points.items()}
        self.assertTrue(shoulder.accepts(("both",1,2.**-36),shoulder.features(changed,-2.)))

    def test_curve_maximum_and_rule_counts(self):
        x=(-2.,-1.,0.,1.,2.)
        values=[3.-(v-.2)**2-.05*(v-.2)**4 for v in x]
        self.assertAlmostEqual(anchors.quartic(x,values,0.),3.,places=12)
        self.assertEqual([len(tuple(m.candidates())) for m in (rules,anchors,shoulder)],[197,106,73])
        self.assertEqual(len(design.CELLS),54)
        self.assertEqual(len(design.panel_cells("challenge-b")),6)

    def test_unknown_grid_and_overbudget(self):
        with self.assertRaises(ValueError): run("integrated",lambda x:x*x,(-1.,1.),phase=.375,budget=257)
        with self.assertRaises(ValueError): run("integrated",lambda x:x*x,(-1.,1.),phase=.3)

    def test_public_entry_runs_the_recorded_policy(self):
        obj=design.objective(P,0,.0125,.25)
        result=minimize(obj,(-16.,16.))
        mode=result["decision"]["mode"]
        self.assertIn(mode,("exterior","integrated"))
        self.assertEqual(result["physical"],256)
        self.assertEqual(result["trace_sha256"],run(mode,obj,(-16.,16.),phase=.125)["trace_sha256"])
