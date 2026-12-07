import hashlib
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from math import nextafter
from experiments import inner_band, long_slope
from experiments.affine_finish.solver import PAIR
from experiments.phase_slope import design,grid,run
from experiments.three_valleys.prepare import unpack_block

class PhaseSlopeTests(unittest.TestCase):
    def test_shift_preserves_bounds_interior_spacing_and_boundary_gap_priority(self):
        expected={-1:(.75,1.25),0:(1.,1.),1:(1.25,.75),2:(1.5,.5)}
        for tick,(left,right) in expected.items():
            with self.subTest(tick=tick):
                probes,xs,ranks,gaps=grid(0.,207.,208,tick)
                self.assertEqual(len(set(probes)),208)
                self.assertEqual((xs[0],xs[-1]),(0.,207.))
                self.assertAlmostEqual(xs[1]-xs[0],left)
                self.assertAlmostEqual(xs[-1]-xs[-2],right)
                self.assertEqual(sorted(ranks),list(range(207)))
                self.assertEqual(sorted(-w for w,_,_,_ in gaps),
                                 sorted([1_000_000]*205+[round(left*1.e6),round(right*1.e6)]))
    def test_closed_eight_float_window(self):
        x=design.RAW_LOW
        for j in range(8):
            self.assertTrue(design.accepts_raw(x))
            if j<7: x=nextafter(x,math.inf)
        self.assertEqual(x,design.RAW_HIGH)
        for x in (nextafter(design.RAW_LOW,0.),nextafter(design.RAW_HIGH,math.inf),-design.RAW_LOW,None):
            self.assertFalse(design.accepts_raw(x))
    def test_phase_zero_recovers_published_policies(self):
        b=unpack_block((5.43,1.,-3.,1.,.19,6.,2.,0.,0.,0.,1.,0.,1.),"familiar")
        for family in design.FAMILIES:
            fun,bounds,_,_=design.objective(b,family,.015)
            for mode,entry in (("fine",lambda:long_slope.run("fine",fun,bounds,256,True)),
                               ("exterior",lambda:inner_band.run("exterior_window",fun,bounds,256,True))):
                self.assertEqual(run(mode,fun,bounds,capture=True)["observations"],entry()["observations"])
    def test_interleaved_phases_are_deterministic_and_only_charge_the_selected_point(self):
        def trial(t):
            seen=[]
            def f(x):
                y=min((x-2.12)**2-.4,abs(x+5.45)/.015-1.,1.-math.exp(-x*x))
                seen.append((x,y));return y
            r=run("raw",f,(-16.,16.),phase=t/4,capture=True)
            self.assertEqual((r["logical"],r["physical"],len(seen)),(256,256,256))
            self.assertEqual(r["observations"],seen)
            self.assertEqual([x for x,_ in seen[:208]],list(grid(-16.,16.,208,t)[0]))
            self.assertEqual(hashlib.sha256(b"".join(PAIR.pack(*xy) for xy in seen)).hexdigest(),r["evaluations_sha256"])
            return r["trace_sha256"]
        ticks=design.PHASE_TICKS
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(trial,ticks*2)),[trial(t) for t in ticks]*2)
