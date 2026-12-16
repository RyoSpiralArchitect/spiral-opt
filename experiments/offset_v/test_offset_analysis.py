"""Cross-check integer thresholds, ties, matched denominators and loss gates."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
try:
    import numpy as np
except ImportError:
    np = None

from experiments.offset_v import design, ledger


@unittest.skipIf(np is None,"NumPy is needed for the experiment ledgers")
class LedgerTests(unittest.TestCase):
    def test_packed_and_scalar_choices_agree_at_inclusive_edges(self):
        from experiments.offset_v import data, develop
        modes = dict(raw=[1.],scaled=[2.])
        examples = []
        for j,tol in enumerate(design.TOLERANCE):
            for high in (False,True):
                feature = dict(distance=design.DISTANCE[j],error=design.ERROR[j] if j<7 else 9.,
                               local=tol,raw=1.+tol,scaled=2.-2*tol,improved=bool(j%2))
                if high:
                    feature.update(local=np.nextafter(tol,1.),raw=np.nextafter(1.+tol,2.),
                                   scaled=np.nextafter(2.-2*tol,1.),improved=not feature["improved"])
                examples.append(feature)
        records = b"".join(ledger.encode(255 if i<8 else 512,i,1,3,x,.01,1e-8) for i,x in enumerate(examples))
        rows = np.frombuffer(records,dtype=ledger.dtype())
        self.assertEqual(len(rows),16)
        with TemporaryDirectory() as work:
            folder = Path(work)
            data.encode(rows,54,modes).tofile(folder/"test.bins")
            with (folder/"test.groups").open("wb") as target:
                for i in range(3):
                    counts = np.zeros((54,8),dtype="i4")
                    counts[rows["slot"][rows["center"]//256==i],5] = 1
                    target.write(ledger.group(54).pack(bytes(32),*counts.ravel()))
            groups = data.blocks(folder/"test.groups",54)
            decoded = data.decode(groups,folder/"test.bins")
            for key,expected in data.bins(rows,modes).items():
                np.testing.assert_array_equal(expected,decoded[key])
            all_rules = develop.sweep(decoded,np.ones(len(rows),dtype=bool))
            for i,rule in enumerate(design.RULES):
                expected = [bool(i and rule.accepts(obs,modes)) for obs in examples]
                self.assertEqual(all_rules[i],sum(expected),i)
                if i%127==0 or i in (84,2007):
                    self.assertEqual(expected,data.use(decoded,i).tolist())
            with (folder/"test.bins").open("ab") as fp:
                fp.write(b"x")
            with self.assertRaises(AssertionError):
                data.decode(groups,folder/"test.bins")

    def test_net_gain_cannot_hide_a_lost_hit_or_a_missing_denominator(self):
        from experiments.offset_v import score
        result = score.hits(np.array([1,1,4,8]),np.array([0,1,3,2]),np.array([2,3,1,2]),2,10,2,5)
        self.assertEqual([result[k] for k in ("gained","lost","net","squared_center_sum")],[2,1,1,5])
        self.assertFalse(score.checks({"strict":result,"coarse":{"lost":0}},{},[],True)["strict_preserved"])
        a = dict(strict=dict(gained=0,ci99=[.001,.002],lost=0),targets=0,coarse=dict(lost=0))
        tests = score.checks(a,{"depth":a,"independent":a},[a]*54,False)
        self.assertFalse(tests["recover_30"])
        self.assertTrue(tests["strict_preserved"])

    def test_eligibility_precedes_minimum_recovery_then_fewer_changes(self):
        from experiments.offset_v import develop
        table = np.zeros((8857,11),dtype="i8")
        table[1:5,5:] = 10
        table[1,2] = 1
        table[2,5] = 9
        table[2,4] = 100
        table[3,0] = 11
        table[4,0] = 10
        self.assertEqual(develop.choose([([10]*6,table)])["candidate"],4)
        table[1:5,1] = 1
        self.assertEqual(develop.choose([([10]*6,table)])["candidate"],0)


if __name__=="__main__":
    unittest.main()
