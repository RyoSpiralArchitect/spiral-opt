"""Regression checks on the recorded study and on rejection paths."""
import json
import unittest

from experiments.outer_v import RESULTS, layout, remainder


def read(key):
    return json.loads((RESULTS/(key+".json")).read_text())


class EvidenceTests(unittest.TestCase):
    def test_strict_targets_are_distinct_from_the_larger_curvature_pool(self):
        for p,near,total in (("confirm-a",168,238),("confirm-b",201,282)):
            scored = read(p)["by_rule"]["2"]
            a = scored["linear"]
            self.assertEqual((a["targets"],a["curvature_targets"]),(near,total))
            self.assertEqual(a["strict"]["gained"],near)
            self.assertEqual(a["better"],a["changed"])
            self.assertEqual(a["changed"],scored["all"]["changed"])
            self.assertEqual(read(p+"-remainder")["remaining"],total-near)

    def test_diagnostic_predictions_do_not_require_improvement(self):
        left = read("confirm-b-remainder")["records"]
        self.assertTrue(all(remainder.predictions(left).values()))
        self.assertFalse(any(remainder.predictions([]).values()))
        self.assertEqual(sum(r["reason"]=="exact" and not r["improved"] for r in left),61)

    def test_calibration_has_no_switches_at_the_other_widths(self):
        for p in ("stress-a","stress-b"):
            report = read(p)
            a = report["by_rule"]["2"]
            self.assertGreater(a["linear"]["targets"],0)
            self.assertEqual(a["all"]["changed"],0)
            self.assertTrue(all(report["gates"].values()))

    def test_a_single_gross_loss_vetoes_even_positive_net_gain(self):
        from experiments.outer_v import score
        selection = read("selection")
        panels = {p:read(p) for p in layout.FRESH}
        self.assertEqual(score.adoption(panels,selection),read("adoption"))
        for p,r in panels.items():
            active = r["by_rule"]["2"]
            stress = p.startswith("stress")
            for key in ("coarse","strict","ultra"):
                with self.subTest(panel=p,key=key):
                    total = dict(active["all"])
                    total[key] = dict(total[key],lost=1,gained=100,net=99)
                    gates = score.checks(total,active["linear"],stress)
                    self.assertFalse(gates[key+"_preserved"])
                    changed = panels|{p:r|dict(gates=gates)}
                    self.assertEqual(score.adoption(changed,selection)["rule"],0)

    def test_recovery_requires_nonempty_denominator_and_strictly_positive_lower_bound(self):
        from experiments.outer_v import score
        total = read("confirm-a")["by_rule"]["2"]["all"]
        def ok(denominator,gain,lower):
            row = dict(targets=denominator,strict=dict(gained=gain,ci99=[lower,1.]))
            return all(score.checks(total,row,False).values())
        self.assertTrue(ok(10,9,.01))
        self.assertFalse(ok(10,8,.01))
        self.assertFalse(ok(10,9,0.))
        self.assertFalse(ok(0,0,.01))
