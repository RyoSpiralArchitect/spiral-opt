import json
import struct
import unittest

from experiments import flank_reopen
from experiments.background_crossing import HERE,design,guards,minimize,run


# First old A witness and first protected strict loss of each non-linear family for rule 4.
CASES=(
    (26,(-13.116253788702785,1.,3.5693741868946227,1.316252964249079,.17822579058766397,5.668591885608251)),
    (6,(-13.107290073832901,-1.,9.876277143544282,1.1436927303390916,.1407855240430107,6.007735612464544)),
    (32,(-13.132278815651242,1.,10.931370093056929,.886426638186592,.23640385296159405,4.090169051711821)),
)


class CrossingTests(unittest.TestCase):
    def test_paid_witness_and_protected_controls(self):
        for slot,p in CASES:
            with self.subTest(slot=slot):
                phase,family,width,depth,central=design.parent.CELLS[slot]
                f=design.parent.previous.objective(p,family,width,depth,central)
                old=flank_reopen.run(119,f,(-16,16),phase=phase/8,capture=True)
                baseline=run("parent",f,(-16,16),phase=phase/8,capture=True)
                calls=[]
                def objective(x):
                    y=f(x);calls.append((x,y));return y
                new=run(604,objective,(-16,16),phase=phase/8,capture=True)
                self.assertEqual(old["observations"],baseline["observations"])
                self.assertEqual(new["observations"],calls)
                self.assertEqual(calls[:-1],old["observations"][:-1])
                self.assertEqual(len(calls),256)
                if family==0:
                    v=run(606,f,(-16,16),phase=phase/8)
                    self.assertGreater(old["fun"]+1,.001)
                    self.assertLessEqual(v["fun"]+1,.001)
                    self.assertGreater(v["fun"]+1,1e-8)
                    self.assertLessEqual(new["fun"]+1,1e-8)
                else:
                    self.assertEqual(calls,old["observations"])
                    self.assertLessEqual(new["fun"]+1,.001)
                    self.assertGreater(run(4,f,(-16,16),phase=phase/8)["fun"]+1,.001)

    def test_interventions_and_budget(self):
        p=CASES[0][1]
        for regime in range(6):
            with self.subTest(regime=regime):
                a,d=design.shape(p[0],regime)
                f=design.objective(p,0,.0125,regime)
                self.assertEqual(f(p[0]),-d)
                if regime==4: self.assertEqual(d,2*a-1)
                new=run("selected",f,(-16,16))
                self.assertEqual(new["physical"],256)
                self.assertEqual(new["trace_sha256"],run(604,f,(-16,16))["trace_sha256"])
        with self.assertRaises(ValueError): run(631,abs,(-16,16))
        with self.assertRaises(ValueError): run(604,abs,(-16,16),budget=257)
        self.assertEqual(len(design.RULES)+len(guards.RULES)-1,631)

    def test_reference_commits_separate_endpoints_in_native_order(self):
        from experiments.background_crossing.reference import verify_case
        from experiments.three_valleys.prepare import PARAM

        raw = bytes.fromhex(
            "4ee117da55272ac0000000000000f03f3dc34adc51960c40da331987cea6f43f"
            "f9e58b31a1efc43fc97acc7905a71b40a82a9a29095102400000000000000000"
            "00000000000000000000000000000000000000000000f03f0000000000000000"
            "000000000000f03f"
        )
        for slot in (20, 23):
            with self.subTest(slot=slot):
                tick, family, width, population = design.CELLS[slot]
                objective = design.objective(PARAM.unpack(raw), family, width, population)
                decision = run(604, objective, (-16,16), phase=tick/8)["decision"]
                old = decision["previous"]["offer"]
                extras = {}
                for _, coordinates in decision["models"]:
                    for x in coordinates:
                        if x not in (old["native"], old["vertex"]) and x not in extras:
                            extras[x] = objective(x)
                self.assertEqual(len(extras), 2)
                expected = bytes([len(extras)]) + b"".join(struct.pack("<dd", x, y) for x, y in extras.items())
                blob, _, _, _ = verify_case(raw, 12_582_766, slot)
                self.assertEqual(blob[-len(expected):], expected)

    def test_published_adoption(self):
        rule=json.loads((HERE/"results/adoption.json").read_text())["rule"]
        f=lambda x:abs(x-.3)
        self.assertEqual(minimize(f,(-16,16))["trace_sha256"],run(rule,f,(-16,16))["trace_sha256"])
