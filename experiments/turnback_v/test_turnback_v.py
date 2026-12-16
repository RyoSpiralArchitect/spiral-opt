import json
import math
import unittest

from experiments import flank_reopen
from experiments.background_crossing.design import shape
from experiments.turnback_v import HERE, contrast, design, evidence, minimize, run, score
from experiments.turnback_v.location import displacement


# Historical panel A, center 33113. B, center 608783. A, center 12451196.
GAIN = (18, (-13.07760414435469, 1., 4.188655056260085, 1.1342087958785547,
             .13072286920134668, 5.398393014405089))
RIPPLE = (16, (-13.111514373110777, -1., 5.451503429041809, 1.3089144132789592,
               .14067666316296856, 4.370891206855932))
QUADRATIC = (32, (-13.112597100302748, 1., 6.4666064373037395, .8765169397909491,
                  .13877103245750394, 5.169949953396963))


class TurnbackTests(unittest.TestCase):
    def solve(self,case,rule):
        slot,p = case
        t,f,w,r = design.CELLS[slot]
        fn = design.objective(p,f,w,r)
        obs = []
        def callback(x):
            self.assertLess(len(obs),256)
            y = fn(x)
            obs.append((x,y))
            return y
        result = run(rule,callback,(-16,16),phase=t/8,capture=True)
        self.assertEqual(obs,result["observations"])
        self.assertEqual((256,256,256),(len(obs),result["logical"],result["physical"]))
        self.assertEqual(result["fun"],min(y for _,y in obs))
        original = flank_reopen.run(119,fn,(-16,16),phase=t/8,capture=True)
        self.assertEqual(obs[:255],original["observations"][:255])
        self.assertEqual(result["decision"]["planned"],original["observations"][-1][0])
        return result

    def test_only_the_last_paid_point_changes_at_a_recovered_target(self):
        old = self.solve(GAIN,"parent")
        new = self.solve(GAIN,"selected")
        self.assertNotEqual(new["observations"][-1],old["observations"][-1])
        self.assertTrue(new["decision"]["changed"])
        self.assertGreater(old["fun"]+1,.01)
        self.assertLessEqual(new["fun"]+1,.001)
        self.assertEqual(new,self.solve(GAIN,1478))
        points = sorted(new["observations"][:254])
        i = min(range(254),key=lambda j:points[j][1])
        d = min(points[i][0]-points[i-1][0],points[i+1][0]-points[i][0])
        r = new["decision"]["evidence"]["response"]
        self.assertAlmostEqual(abs(new["observations"][-1][0]-new["observations"][-2][0]),d*displacement(r))
        self.assertAlmostEqual(displacement(-1/6),1/14)

    def test_contrast_saves_both_a_quadratic_and_a_ripple_hit(self):
        for case,tol in ((QUADRATIC,.01),(RIPPLE,.001)):
            with self.subTest(slot=case[0]):
                depth = shape(case[1][0],design.CELLS[case[0]][3])[1]
                before = self.solve(case,"response")
                after = self.solve(case,1478)
                self.assertEqual(after["observations"],self.solve(case,0)["observations"])
                self.assertTrue(before["decision"]["changed"])
                self.assertEqual(before["decision"]["evidence"]["flags"],15)
                self.assertFalse(after["decision"]["changed"])
                self.assertGreater(before["fun"]+depth,tol)
                self.assertLessEqual(after["fun"]+depth,tol)

    def test_missing_coincidence_or_measured_improvement_keeps_the_parent(self):
        out = self.solve(GAIN,1478)
        prior = out["decision"]["previous"]
        last = out["decision"]["planned"]
        trace = out["observations"][:255]
        x,y = trace[-1]
        pred = out["decision"]["evidence"]["predicted"]
        for pair in ((math.nextafter(x,math.inf),y),(x,pred),(x,pred+1)):
            self.assertIsNone(evidence(trace[:254]+[pair],(-16,16),prior,last))
        self.assertIsNone(evidence(trace,(-16,16),prior,prior["offer"]["vertex"]))

    def test_closed_window_and_nonoverlapping_control_edges(self):
        a,b = -1/6,14/8192
        g = 1/6+1/128
        for r in (a,a+b):
            for z in (g-6/1024,g+6/1024):
                self.assertTrue(contrast.accepts(1478,r,1,z))
        for r,z in ((math.nextafter(a,-math.inf),g),(math.nextafter(a+b,math.inf),g),
                    (a,None),(a,math.nextafter(g+6/1024,math.inf))):
            self.assertFalse(contrast.accepts(1478,r,1,z))
        for sign,neighbor in ((-1,"lower_neighbor"),(1,"upper_neighbor")):
            edge = a+sign/512
            self.assertTrue(score.keep("symmetric",edge,1,g,1478))
            self.assertFalse(score.keep(neighbor,edge,1,g,1478))
            self.assertTrue(score.keep(neighbor,math.nextafter(edge,sign*math.inf),1,g,1478))

    def test_contrast_uses_only_first_254_and_survives_an_affine_value_change(self):
        obs = [(i,10.) for i in range(254)]
        obs[11:14] = [(11,-4.),(12,-5.),(13,-3.)]
        obs[220] = (220,1.)
        self.assertEqual(contrast.value(obs+[(255,-10.)]),6/9)
        self.assertEqual(contrast.value([(x,4*y+10) for x,y in reversed(obs)]),6/9)
        obs[220] = (220,10.)
        self.assertIsNone(contrast.value(obs))

    def test_center_pairing_and_protected_gross_losses(self):
        rows = [(0,0,1,2),(0,1,1,2),(1,0,2,1)]
        record = score.summarize(rows,(0,1),[[0,5,5,0,1,2,10]]*2,10)
        self.assertEqual(record["strict"]["net"],1)
        self.assertEqual(record["strict"]["squared_center_sum"],5)
        self.assertFalse(score.gates(record,record)["strict_preserved"])
        self.assertTrue(score.gates(record,record)["coarse_preserved"])

    def test_budget_and_unknown_rules_fail_before_paying(self):
        for rule,budget in ((0,255),(True,256),(1497,256),("unregistered",256)):
            with self.assertRaises(ValueError):
                run(rule,lambda x:self.fail("unexpected evaluation"),(-1,1),budget=budget)
        with self.assertRaises(ValueError):
            run(0,lambda x:math.inf,(-1,1))

    def test_minimize_obeys_the_joint_adoption_record(self):
        decision = json.loads((HERE/"results/adoption.json").read_text())
        rule = decision["rule"]
        self.assertEqual(rule,1478 if decision["adopted"] else 0)
        t,f,w,r = design.CELLS[GAIN[0]]
        actual = minimize(design.objective(GAIN[1],f,w,r),(-16,16),phase=t/8,capture=True)
        self.assertEqual(actual,self.solve(GAIN,rule))
