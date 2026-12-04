import hashlib
import math
import unittest

from experiments import gate_correction, local_ripple, veto_finish
from experiments.affine_finish.solver import canonical, PAIR
from experiments.refinement_sweep.cases import make_blocks
from experiments.three_valleys.design import make_case
from experiments.veto_finish import geometry, lock


class VetoGeometryTests(unittest.TestCase):
    def test_quadratic_vertex_and_scale(self):
        # Unequal spacing; the three inner samples lie on (x - 0.25)^2.
        xs=(-2.,-1.,0.,2.,3.)
        points={x:(x-.25)**2 for x in xs}
        evidence=geometry.features(points,.25,.5)
        self.assertAlmostEqual(evidence[4],1.)
        self.assertAlmostEqual(evidence[2],1.)
        self.assertAlmostEqual(evidence[3],1/12)
        transformed={4*x-8:16*y+32 for x,y in points.items()}
        self.assertEqual(evidence,geometry.features(transformed,-7.,-6.))
        reflected=geometry.features({-x:y for x,y in points.items()},-.25,-.5)
        for a,b in zip(evidence,reflected): self.assertAlmostEqual(a,b)

    def test_selected_predicates_are_inclusive_and_conjunctive(self):
        values=(0.,0.,.5,0.,.375,0.)
        self.assertTrue(geometry.accepts(lock.TERMS,values))
        for idx in (2,4):
            modified=list(values)
            modified[idx]=math.nextafter(modified[idx],0.)
            self.assertFalse(geometry.accepts(lock.TERMS,modified))
        self.assertFalse(geometry.accepts((),values))
        lock.verify()


class VetoTrajectoryTests(unittest.TestCase):
    def test_paid_history_for_a_veto_and_an_accepted_v(self):
        blocks=make_blocks("confirm")
        for idx,veto in ((0,False),(41,True)):
            with self.subTest(idx=idx):
                f,bounds,_,_=make_case(blocks[idx],"ripple_decoy",.015)
                c=local_ripple.run_locked(f,bounds,256,capture=True)
                parent=gate_correction.run_locked(f,bounds,256)
                paid=[]
                def objective(x):
                    value=f(x)
                    paid.append((x,value))
                    return value
                result=veto_finish.run_locked(objective,bounds,256,capture=True)
                decision=result["decision"]
                e=decision["final_offer"]
                self.assertIs(e["veto"],veto)
                self.assertEqual(e["curvature_pick"],c["decision"]["picked"])
                self.assertNotEqual(e["curvature_pick"],decision["native"])
                self.assertEqual(paid[:-1],c["observations"][:-1])
                self.assertEqual(paid,result["observations"])
                self.assertEqual((len(paid),len(set(x for x,y in paid)),result["physical"],result["cache_hits"]),(256,256,256,0))
                self.assertEqual(e["features"],geometry.features(dict(paid[:-1]),decision["native"],e["curvature_pick"]))
                self.assertEqual(result["evaluations_sha256"],(parent if veto else c)["evaluations_sha256"])
                digest=hashlib.sha256(b"".join(PAIR.pack(*p) for p in paid)).digest()
                choice=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+canonical(decision)).digest()
                self.assertEqual(choice.hex(),result["decision_sha256"])
                expected=hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+digest+choice).hexdigest()
                self.assertEqual(result["trace_sha256"],expected)
                self.assertEqual(veto_finish.run_locked(f,bounds,256)["trace_sha256"],expected)

    def test_other_budgets_and_flat_history(self):
        f,bounds,*_=make_case(make_blocks("confirm")[41],"ripple_decoy",.015)
        for n,objective in ((511,f),(512,f),(513,f),(256,lambda x:1.)):
            with self.subTest(budget=n):
                r=veto_finish.run_locked(objective,bounds,n)
                self.assertEqual(r["evaluations_sha256"],local_ripple.run_locked(objective,bounds,n)["evaluations_sha256"])
                self.assertIsNone(r["decision"]["final_offer"]["features"])
                self.assertFalse(r["decision"]["final_offer"]["veto"])
