import csv
import gzip
from pathlib import Path
import tempfile
import unittest

from experiments.allocation_sweep.verify import archived_draws
from experiments.gate_correction import LOCKED_RULE,fit,run_locked,solver,study
from experiments.refinement_sweep.cases import make_case


class CorrectionTests(unittest.TestCase):
    def test_thresholds_apply_only_to_the_previous_choice(self):
        v=dict.fromkeys(solver.FEATURE_NAMES,0.)
        v.update(best_age=16,flat_steps=.5,resolution=1)
        self.assertEqual(solver.choose_cutoff(LOCKED_RULE,v),4)
        v["flat_steps"]=.51
        self.assertEqual(solver.choose_cutoff(LOCKED_RULE,v),2)
        v.update(gain_share4=.5,shoulder=.25,spacing_balance=.25,vertex_gain=1/256)
        self.assertEqual(solver.choose_cutoff(LOCKED_RULE,v),2)
        v["spacing_balance"]=.26
        self.assertEqual(solver.choose_cutoff(LOCKED_RULE,v),4)

    def test_real_observations_and_both_reversed_paths(self):
        self.assertEqual(fit.load_lock(study.SELECTION,study.LOCK),LOCKED_RULE)
        fixtures=(("confirm",0,"flat_needle",256,(4,4)),("confirm",0,"asymmetric",256,(2,2)),
                  ("confirm",89,"ripple_decoy",256,(2,4)),("transfer",66,"cusp",512,(4,2)))
        for stage,i,family,budget,expected in fixtures:
            with self.subTest(family=family):
                block=archived_draws(i+1,89765,stage)[i]
                f,bounds,_,_=make_case(block,family,.015)
                paid,control=[],[]
                def record(buf):
                    def call(x):
                        y=f(x)
                        buf.append((x,y))
                        return y
                    return call
                out=run_locked(record(paid),bounds,budget,capture=True)
                k=out["chosen_cutoff"]
                old=solver.previous.choose_cutoff(solver.PREVIOUS,out["features"])
                self.assertEqual((old,k),expected)
                fixed=solver.original.terminal.run_rule(f"t{k}-vertex",record(control),bounds,budget,capture=True)
                self.assertEqual((paid,out["trace"],len(paid)),(control,fixed["trace"],budget))

    def test_parts_can_be_reused_only_for_the_same_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"parts").mkdir()
            blocks=archived_draws(2,69742,"confirm")
            args=(root,"test","familiar",0,blocks,LOCKED_RULE)
            first=study.make_part(args)
            self.assertEqual(study.make_part(args),first)
            with self.assertRaises(ValueError):
                study.make_part((root,"other",*args[2:]))
            with gzip.open(root/"parts/0000000/rows.csv.gz","rt",newline="") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),32)
            self.assertEqual([i for i,r in enumerate(rows) if r["block_sha256"]],[15,31])


if __name__=="__main__":
    unittest.main()
