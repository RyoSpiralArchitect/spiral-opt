import hashlib
import unittest

from experiments import flank_height, local_ripple, three_valleys
from experiments.affine_finish.solver import PAIR, canonical
from experiments.local_ripple import geometry, lock
from experiments.refinement_sweep.cases import make_blocks
from experiments.three_valleys.design import make_case


class LocalGeometryTests(unittest.TestCase):
    def test_normalized_quadratic_and_sampling_resolution(self):
        bounds = (0., 207.)
        observations = {100 + d: 2*d*d for d in (-.5, -.25, 0., .25, .5)}
        observations.update({0.: 1., 207.: 1.})
        expected = (0., 0., 4., 4.)
        self.assertEqual(geometry.features(observations, bounds, 256, 1.), expected)

        observations[100 + 1/128] = .875
        observations[103.] = .75
        self.assertEqual(geometry.features(observations, bounds, 256, 1.), expected)
        transformed = {3*x-2: 8*y+4 for x, y in observations.items()}
        self.assertEqual(geometry.features(transformed, (-2., 619.), 256, 1.), expected)

    def test_missing_support_and_inclusive_threshold(self):
        for observations in ({0.: 7., 207.: 7.}, {100.: 0., 100.25: .2, 207.: 1.}):
            self.assertEqual(geometry.features(observations, (0., 207.), 256, 1.), (0.,)*4)
        rule = (lock.RADIUS, lock.ATOMS)
        self.assertEqual(geometry.mask(rule, (0., 0., 0., 63.999)), 0)
        self.assertEqual(geometry.mask(rule, (0., 0., 0., 64.)), 1)


class LocalTrajectoryTests(unittest.TestCase):
    def check_trajectory(self, family, budget, reference, checked, accepted):
        objective, bounds, _, _ = make_case(make_blocks("confirm")[0], family, .015)
        height = flank_height.run_locked(objective, bounds, budget, capture=True)
        three = three_valleys.run_locked(objective, bounds, budget, capture=True)
        self.assertNotEqual(height["decision"]["picked"], three["decision"]["picked"])
        expected = three if reference == "three" else height
        paid = []

        def observe(x):
            y = objective(x)
            paid.append((x, y))
            return y

        result = local_ripple.run_locked(observe, bounds, budget, capture=True)
        self.assertEqual(paid, expected["observations"])
        self.assertEqual(result["observations"], paid)
        self.assertEqual((len(paid), result["logical"], result["physical"], result["cache_hits"]),
                         (budget, budget, budget, 0))
        decision = result["decision"]
        self.assertEqual(decision["policy"], local_ripple.LOCKED_RULE)
        shape = decision["valley"]
        self.assertEqual(shape["local_features"] is not None, checked)
        self.assertEqual(bool(shape["local_atom_mask"]), accepted)
        if checked:
            self.assertGreaterEqual(shape["valleys"], 3)
            recomputed = geometry.features(dict(paid[:-1]), bounds, budget, lock.RADIUS)
            self.assertEqual(shape["local_features"], recomputed)
        raw = b"".join(PAIR.pack(*p) for p in paid)
        digest = hashlib.sha256(raw).digest()
        self.assertEqual(decision["prefix_sha256"], hashlib.sha256(raw[:-16]).hexdigest())
        self.assertEqual(result["evaluations_sha256"], digest.hex())
        choice = hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0" + canonical(decision)).digest()
        self.assertEqual(result["decision_sha256"], choice.hex())
        trace = hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0" + digest + choice).hexdigest()
        self.assertEqual(result["trace_sha256"], trace)
        self.assertEqual(local_ripple.run_locked(objective, bounds, budget)["trace_sha256"], trace)

    def test_256_can_accept_or_decline_a_distinct_v_offer(self):
        self.check_trajectory("ripple_decoy", 256, "three", True, True)
        self.check_trajectory("smooth_three", 256, "height", True, False)

    def test_512_and_neighboring_budgets(self):
        for budget in (511, 512, 513):
            with self.subTest(budget=budget):
                self.check_trajectory("smooth_three", budget, "three" if budget == 512 else "height",
                                      False, False)

    def test_flat_objective_has_no_fitted_valley(self):
        for budget in (256, 512):
            with self.subTest(budget=budget):
                result = local_ripple.run_locked(lambda x: 1., (-16., 16.), budget)
                self.assertIsNone(result["decision"]["valley"])
                self.assertNotIn("observations", result)
