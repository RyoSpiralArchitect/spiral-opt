import json
import math
import unittest

from experiments.background_crossing.design import shape
from experiments.measured_v.geometry import offer
from experiments.offset_v import RESULTS, design, incumbent, layout, observe, run, transfer
from experiments.turnback_v.test_turnback_v import GAIN


# Prior A, centers 63120, 146455, 1384 and 540, all in development.
OFFSET = (30, (-13.126458813232212, 1., 9.835268340650627, .9303788281316234,
               .17242961553729402, 6.478021035465983))
IMPROVED = (31, (6.6516607506692536, 1., -2.6333448590490125, 1.44365489551415,
                 .24803284055609087, 7.26427284397228))
RIPPLE = (16, (-8.481932486353315, -1., 8.108827917118965, 1.282958568070094,
               .12150949967503011, 5.212740693242787))
BOWL = (2, (5.455970036543661, 1., -6.314408198807433, .8507839317178123,
            .2599356398718651, 6.375042349541952))


def objective(case):
    slot,params = case
    t,f,w,r = layout.CELLS[slot]
    return layout.objective(params,f,w,r), t/8, shape(params[0],r)[1]


class OffsetTests(unittest.TestCase):
    def solve(self,case,key,solver=run):
        fn,phase,depth = objective(case)
        calls = []
        def callback(x):
            self.assertLess(len(calls),256)
            y = fn(x)
            calls.append((x,y))
            return y
        result = solver(key,callback,(-16,16),phase=phase,capture=True)
        self.assertEqual((256,256,256),(result["logical"],result["physical"],len(calls)))
        self.assertEqual(result["observations"],calls)
        self.assertEqual(result["fun"],min(y for _,y in calls))
        previous = incumbent.run(1478,fn,(-16,16),phase=phase,capture=True)
        self.assertEqual(calls[:255],previous["observations"][:255])
        self.assertEqual(result["decision"]["planned"],previous["observations"][-1][0])
        self.assertEqual(result["decision"]["changed"],calls[-1]!=previous["observations"][-1])
        return result,result["fun"]+depth

    def test_either_direction_can_correct_a_miss(self):
        for case,improved in ((OFFSET,False),(IMPROVED,True)):
            with self.subTest(improved=improved):
                old,a = self.solve(case,"parent")
                new,b = self.solve(case,"selected")
                self.assertGreater(a,.001)
                self.assertLessEqual(b,1e-8)
                self.assertEqual(new,self.solve(case,2007)[0])
                split = self.solve(case,"improved" if improved else "unimproved")[0]
                self.assertEqual(new["observations"],split["observations"])
                ignored = self.solve(case,"unimproved" if improved else "improved")[0]
                self.assertEqual(ignored["observations"],old["observations"])
                evidence = new["decision"]["evidence"]
                self.assertEqual(evidence["improved"],improved)
                self.assertGreater(evidence["distance"],0.)
                self.assertIsNone(new["decision"]["coincident"])
                if not improved:
                    self.assertGreater(evidence["distance"],.25)
                    self.assertGreater(a,.01)
                equivalent = self.solve(case,"frozen",transfer.run)[0]
                self.assertEqual(new,equivalent)

    def test_predict_at_actual_location_and_reject_duplicate_points(self):
        paid = self.solve(OFFSET,"parent")[0]["observations"][:255]
        obs = observe(paid,(-16,16))
        pre = paid[:254]
        x,y = paid[-1]
        g = offer(pre,(-16,16),math.nan)
        self.assertNotEqual(x,g["probe"])
        predicted = g["predicted"]+g["steep"]*abs(x-g["probe"])
        self.assertEqual(obs["error"],abs(y-predicted)/(max(v for _,v in pre)-g["y"]))
        for point in (pre[10],(g["probe"],y),(-16.,y),(16.,y)):
            self.assertIsNone(observe(pre+[point],(-16,16)))
        scaled = observe([(u,2*v) for u,v in paid],(-16,16))
        self.assertEqual(scaled["scaled"],obs["scaled"])
        self.assertEqual(scaled["raw"],2*obs["raw"])

    def test_preserve_exact_return_and_two_distinct_losses(self):
        new,_ = self.solve(GAIN,"selected")
        self.assertTrue(new["decision"]["inherited"])
        self.assertFalse(new["decision"]["changed"])
        self.assertIsNone(new["decision"]["evidence"])
        for case,limit in ((BOWL,.01),(RIPPLE,.001)):
            restricted,a = self.solve(case,"selected")
            wide,b = self.solve(case,"no_slope")
            self.assertFalse(restricted["decision"]["changed"])
            self.assertTrue(wide["decision"]["changed"])
            self.assertLessEqual(a,limit)
            self.assertGreater(b,limit)

    def test_fixed_rule_boundaries_and_unused_error(self):
        self.assertEqual(len(design.RULES),8857)
        q = design.RULES[2007]
        self.assertEqual(q,design.Rule("scaled",0,"all",6,8))
        modes = {"scaled":[1.]}
        obs = dict(distance=.5,error=1e12,improved=False,scaled=1+2**-46)
        self.assertTrue(q.accepts(obs,modes))
        for key in ("distance","scaled"):
            changed = obs | {key:math.nextafter(obs[key],math.inf)}
            self.assertFalse(q.accepts(changed,modes))
        self.assertFalse(q.accepts(None,modes))
        self.assertFalse(q.accepts(obs|{"scaled":0.},modes))
        self.assertEqual(transfer.modes("frozen"),json.loads((RESULTS/"calibration.json").read_text())["modes"])
        self.assertEqual(transfer.modes("union")["scaled"],transfer.modes("frozen")["scaled"]+
                         transfer.modes("additional")["scaled"])

    def test_invalid_budget_phase_or_rule_fails_before_first_payment(self):
        for rule,budget,phase in ((-1,256,.125),(8857,256,.125),(True,256,.125),("bad",256,.125),
                                  (2007,255,.125),(0,256,.1)):
            with self.assertRaises(ValueError):
                run(rule,lambda _:self.fail("unexpected call"),(-16,16),budget,phase)


if __name__=="__main__":
    unittest.main()
