import math
import unittest
from experiments import valley_scale
from experiments.flank_reopen import design,evidence,run,selected


# First A-development witness in each named stratum on the -3/8 scout.
EXAMPLES=(
    (14,4,True,(-13.197877225378065,-1.,11.971101394190216,1.1461356312502136,.13321237772349043,5.060989543271722,2.748574502731463)),
    (15,2,True,(-13.176461980173656,-1.,8.552009376581655,1.1602448543781771,.24617087009176788,6.045235089669887,2.415591906143038)),
    (22,2,False,(11.226689115193196,-1.,-8.608321113856748,1.3607631795998243,.18504947084903184,5.158503555349304,2.055303291736637)),
)

class FlankTests(unittest.TestCase):
    def test_closed_observations_and_parent_parity(self):
        for slot,status,rescued,p in EXAMPLES:
            with self.subTest(slot=slot):
                t,f,w,d,bg=design.CELLS[slot]
                obj=design.previous.objective(p,f,w,d,bg)
                old=valley_scale.run("integrated",obj,(-16,16),256,t/8,capture=True)
                parent=run("parent",obj,(-16,16),phase=t/8,capture=True)
                calls=[]
                def measured(x):
                    y=obj(x);calls.append((x,y));return y
                new=run("selected",measured,(-16,16),phase=t/8,capture=True)
                self.assertEqual(old["observations"],parent["observations"])
                self.assertEqual(len(calls),256)
                self.assertEqual(calls,new["observations"])
                self.assertEqual(calls[:255],parent["observations"][:255])
                self.assertEqual(new["decision"]["status"],status)
                self.assertEqual(new["decision"]["extra"],rescued)
                self.assertLessEqual(new["fun"]+1.,.001)
                if rescued:
                    self.assertGreater(old["fun"]+1.,.001)
                else:
                    risk=run(15,obj,(-16,16),phase=t/8)
                    self.assertGreater(risk["fun"]+1.,.001)

    def test_replay_and_gates(self):
        f=lambda x: abs(x-.45)+.1*math.sin(4*x)**2
        one=run("selected",f,(-16,16))
        self.assertEqual(one["trace_sha256"],run(selected(),f,(-16,16))["trace_sha256"])
        self.assertEqual(len(design.RULES),286)
        self.assertEqual(design.RULES[15].statuses,(0,1,2,4))
        self.assertEqual(evidence({0.:0.,1.:1.},.05),1)
        with self.assertRaises(ValueError): run("selected",f,(-16,16),budget=257)
        with self.assertRaises(ValueError): run("selected",f,(-16,16),phase=.31)

    def test_adopted_entry_point(self):
        from experiments.flank_reopen import HERE,minimize
        import json
        record=json.loads((HERE/"results/adoption.json").read_text())
        f=lambda x: (x-.7)**2
        self.assertEqual(minimize(f,(-16,16))["trace_sha256"],run(record["rule"],f,(-16,16))["trace_sha256"])
