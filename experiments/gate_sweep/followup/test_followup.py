import json
import unittest

from experiments.gate_sweep.followup import LOCKED_RULE, policy, run_locked
from experiments.gate_sweep.followup import fit
from experiments.refinement_sweep.cases import make_case
from experiments.allocation_sweep.verify import archived_draws
from experiments.terminal_sweep import solver as fixed


class FollowupTests(unittest.TestCase):
    def test_threshold_equality_and_either_region(self):
        values = dict(gain_share4=0.5,shoulder=0.25,resolution=1.0,isolation=0.0)
        self.assertEqual(policy.choose_cutoff(LOCKED_RULE,values),4)
        values["shoulder"] = 0.249
        self.assertEqual(policy.choose_cutoff(LOCKED_RULE,values),2)
        values.update(resolution=1/32,isolation=0.5)
        self.assertEqual(policy.choose_cutoff(LOCKED_RULE,values),4)
        values["isolation"] = 0.499
        self.assertEqual(policy.choose_cutoff(LOCKED_RULE,values),2)

    def test_public_rule_matches_locked_choice_and_real_paths(self):
        path = fit.PRIOR/"followup/development/selection.json"
        self.assertEqual(LOCKED_RULE,json.loads(path.read_text())["winner"])
        self.assertEqual(LOCKED_RULE,fit.load_lock(path,"99d2c852d43fb8e24d4daf9017be06028ce5c1807abb6a09cd680329fabdf4e1"))
        seen=set()
        for block in archived_draws(4,64259,"transfer"):
            for family in ("chirp","cusp","edge_well"):
                f,bounds,_,_=make_case(block,family,0.06)
                actual,expected=[],[]
                def recorded(archive):
                    def call(x):
                        y=f(x)
                        archive.append((x,y))
                        return y
                    return call
                result=run_locked(recorded(actual),bounds,256,capture=True)
                cutoff=result["chosen_cutoff"]
                control=fixed.run_rule(f"t{cutoff}-vertex",recorded(expected),bounds,256,capture=True)
                self.assertEqual(len(actual),256)
                self.assertEqual(actual,expected)
                self.assertEqual(result["trace"],control["trace"])
                self.assertEqual(result["branch_trace_sha256"],control["trace_sha256"])
                seen.add(cutoff)
        self.assertEqual(seen,{2,4})


if __name__ == "__main__":
    unittest.main()
