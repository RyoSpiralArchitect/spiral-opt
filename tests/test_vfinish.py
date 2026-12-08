"""Verify the frozen standalone policy against its independent research implementation.

The saved witnesses are existing examples, not fresh experimental evidence.  Small
additional cases exercise the export across every registered scout phase.  The
full ordered callback stream, rather than just the final minimum, is the parity
contract.
"""
import ast
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import spiral_vfinish as standalone
from experiments import flank_reopen as reference
from experiments.background_crossing import design as crossing_design
from experiments.valley_scale import design as valley_design


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("fixtures") / "vfinish_witnesses.json"
PHASES = (0.0, -0.25, 0.25, 0.5, -0.375, 0.125, 0.375)
PAIR = struct.Struct(">dd")


def witness_objective(case):
    if case["generator"] == "valley":
        return valley_design.objective(
            case["parameters"], case["family"], case["width"],
            case["competitor_depth"], case["central"],
        )
    if case["generator"] == "crossing":
        return crossing_design.objective(
            case["parameters"], case["family"], case["width"], case["regime"],
        )
    raise ValueError("unknown witness generator")


class StandaloneParityTests(unittest.TestCase):
    def test_witness_sources_match_the_recorded_reference(self):
        record = json.loads(FIXTURE.read_text())
        self.assertEqual(standalone.REFERENCE_COMMIT, record["reference_commit"])
        for relative, expected in record["source_sha256"].items():
            with self.subTest(source=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected)

    def test_export_source_digests_match_the_retained_numerical_reference(self):
        self.assertTrue(standalone.SOURCE_SHA256)
        for relative, expected in standalone.SOURCE_SHA256.items():
            with self.subTest(source=relative):
                self.assertRegex(expected, r"^[0-9a-f]{64}$")
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected)

    def assert_accounting(self, result, calls, bounds, expected_calls=256):
        self.assertEqual(result["observations"], calls)
        self.assertEqual(
            (result["physical"], result["logical"], len(calls)),
            (expected_calls, expected_calls, expected_calls),
        )
        self.assertTrue(all(bounds[0] <= x <= bounds[1] for x, _ in calls))
        self.assertTrue(all(math.isfinite(x) and math.isfinite(y) for x, y in calls))
        # The first minimum wins ties in the paid archive.
        self.assertEqual((result["x"], result["fun"]), min(calls, key=lambda pair: pair[1]))
        stream = b"".join(PAIR.pack(x, y) for x, y in calls)
        evaluations = hashlib.sha256(stream).digest()
        decision_bytes = json.dumps(
            result["decision"], sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode()
        decision = hashlib.sha256(decision_bytes).digest()
        self.assertEqual(result["evaluations_sha256"], evaluations.hex())
        self.assertEqual(result["decision_sha256"], decision.hex())
        self.assertEqual(
            result["trace_sha256"],
            hashlib.sha256(b"spiral-opt/flank-reopen/run/v1\0" + evaluations + decision).hexdigest(),
        )

    def compare(self, objective, bounds=(-16.0, 16.0), phase=0.125, expected_calls=256):
        calls = []

        def measured(x):
            value = objective(x)
            calls.append((x, float(value)))
            return value

        actual = standalone.minimize(measured, bounds, phase=phase, capture=True)
        expected = reference.run(119, objective, bounds, phase=phase, capture=True)
        self.assert_accounting(actual, calls, bounds, expected_calls)
        # Binary comparison also detects a change in the sign bit of zero.
        self.assertEqual(
            b"".join(PAIR.pack(*point) for point in actual["observations"]),
            b"".join(PAIR.pack(*point) for point in expected["observations"]),
        )
        self.assertEqual(actual, expected)
        return actual

    def test_published_rescue_and_protection_witnesses(self):
        records = json.loads(FIXTURE.read_text())
        self.assertEqual(records["schema_version"], 1)
        for case in records["cases"]:
            with self.subTest(case=case["name"]):
                result = self.compare(witness_objective(case), phase=case["phase"])
                if "expected_status" in case:
                    self.assertEqual(result["decision"]["status"], case["expected_status"])
                    self.assertEqual(result["decision"]["extra"], case["expected_extra"])

    def test_every_registered_phase_on_fresh_bounded_objectives(self):
        # These deterministic smoke cases test export equivalence, not quality.
        rng = random.Random(20261208)
        center = rng.uniform(-1.0, 1.0)
        second = rng.uniform(2.0, 4.0)
        cases = (
            ("flat-signed-zero", lambda x: -0.0, (-16.0, 16.0)),
            ("left-boundary", lambda x: x, (-2.0, 5.0)),
            ("bowl", lambda x: (x - center) ** 2, (-2.0, 5.0)),
            ("cusp", lambda x: abs(x - center), (-16.0, 16.0)),
            ("ripple", lambda x: (x - center) ** 2 + 0.2 * math.sin(11.0 * x) ** 2, (-2.0, 5.0)),
            ("competing-wells", lambda x: min((x - second) ** 2 - 0.4, abs((x - center) / 0.025) - 1.0), (-16.0, 16.0)),
        )
        for phase in PHASES:
            for name, objective, bounds in cases:
                with self.subTest(phase=phase, objective=name):
                    self.compare(objective, bounds, phase)

    def test_representability_exhaustion_preserves_the_shorter_reference_run(self):
        # There is no representable midpoint between these valid endpoints.
        # The existing scout still pays for its 208 requests, then stops.
        bounds = (1.0, math.nextafter(1.0, math.inf))
        result = self.compare(lambda x: 0.0, bounds, expected_calls=208)
        self.assertEqual(len({x for x, _ in result["observations"]}), 2)
        self.assertNotIn("offer", result["decision"])

    def test_capture_and_output_mutation_do_not_change_later_runs(self):
        case = json.loads(FIXTURE.read_text())["cases"][0]
        objective = witness_objective(case)
        captured = standalone.minimize(objective, (-16, 16), phase=case["phase"], capture=True)
        ordinary = standalone.minimize(objective, (-16, 16), phase=case["phase"])
        self.assertEqual({k: v for k, v in captured.items() if k != "observations"}, ordinary)
        captured["observations"].clear()
        captured["decision"]["offer"]["native"] = 123456.0
        expected = reference.run(119, objective, (-16, 16), phase=case["phase"])
        self.assertEqual(standalone.minimize(objective, (-16, 16), phase=case["phase"]), expected)

    def test_each_run_remeasures_the_callback(self):
        calls = []

        def objective(x):
            calls.append(x)
            return (x - 0.7) ** 2

        one = standalone.minimize(objective, (-16, 16), capture=True)
        two = standalone.minimize(objective, (-16, 16), capture=True)
        self.assertEqual(len(calls), 512)
        self.assertEqual(calls[:256], calls[256:])
        self.assertEqual(one, two)


class StandaloneContractTests(unittest.TestCase):
    def test_invalid_requests_make_no_objective_calls(self):
        calls = []

        def objective(x):
            calls.append(x)
            return x * x

        invalid = [
            {"budget": budget} for budget in (0, 255, 257, True, 256.0)
        ] + [
            {"phase": phase} for phase in (0.3, math.nan, math.inf)
        ]
        for options in invalid:
            with self.subTest(options=options):
                with self.assertRaises((TypeError, ValueError)):
                    standalone.minimize(objective, (-1.0, 1.0), **options)
                self.assertEqual(calls, [])
        for bounds in ((1.0, 1.0), (2.0, 1.0), (math.nan, 1.0), (-math.inf, 1.0), (0.0, math.inf), (-1e308, 1e308)):
            with self.subTest(bounds=bounds):
                with self.assertRaises((TypeError, ValueError)):
                    standalone.minimize(objective, bounds)
                self.assertEqual(calls, [])

    def test_callback_exception_is_propagated_without_an_extra_call(self):
        class ObjectiveFailure(RuntimeError):
            pass

        for fail_at in (1, 17, 256):
            with self.subTest(fail_at=fail_at):
                calls = []
                error = ObjectiveFailure("intentional callback failure")

                def objective(x):
                    calls.append(x)
                    if len(calls) == fail_at:
                        raise error
                    return (x - 0.7) ** 2

                with self.assertRaises(ObjectiveFailure) as raised:
                    standalone.minimize(objective, (-16, 16))
                self.assertIs(raised.exception, error)
                self.assertEqual(len(calls), fail_at)
        self.assertEqual(
            standalone.minimize(lambda x: (x - 0.7) ** 2, (-16, 16)),
            reference.run(119, lambda x: (x - 0.7) ** 2, (-16, 16)),
        )

    def test_nonfinite_observation_is_rejected_at_the_paid_call(self):
        for invalid in (math.nan, math.inf, -math.inf):
            for fail_at in (1, 17, 256):
                with self.subTest(value=invalid, fail_at=fail_at):
                    calls = []

                    def objective(x):
                        calls.append(x)
                        return invalid if len(calls) == fail_at else (x - 0.7) ** 2

                    with self.assertRaises(ValueError):
                        standalone.minimize(objective, (-16, 16))
                    self.assertEqual(len(calls), fail_at)

    def test_single_file_import_and_run_without_repository_or_site_packages(self):
        # -I ignores PYTHONPATH and the repository; -S removes site packages.
        # The temporary directory contains only the exported module.
        code = r'''
import importlib.util
import json
from pathlib import Path
import sys
path = Path("spiral_vfinish.py").resolve()
spec = importlib.util.spec_from_file_location("spiral_vfinish", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
calls = []
def objective(x):
    calls.append(x)
    return abs(x - 0.7)
result = module.minimize(objective, (-16, 16), capture=True)
assert len(calls) == result["physical"] == result["logical"] == 256
assert not any(name == "experiments" or name.startswith("experiments.") for name in sys.modules)
assert not any(name in sys.modules for name in ("numpy", "scipy", "pytest"))
keys = ("x", "fun", "physical", "logical", "evaluations_sha256", "decision_sha256", "trace_sha256")
print(json.dumps({key: result[key] for key in keys}, sort_keys=True, allow_nan=False))
'''
        with tempfile.TemporaryDirectory(prefix="spiral-vfinish-standalone-") as directory:
            shutil.copyfile(Path(standalone.__file__), Path(directory) / "spiral_vfinish.py")
            process = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c", code],
                cwd=directory, capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        actual = json.loads(process.stdout)
        expected = reference.run(119, lambda x: abs(x - 0.7), (-16, 16))
        self.assertEqual(actual, {key: expected[key] for key in actual})

    def test_export_has_only_standard_library_imports(self):
        parsed = ast.parse(Path(standalone.__file__).read_text())
        imports = set()
        for node in ast.walk(parsed):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "relative imports need other files")
                imports.add(node.module.split(".")[0])
        self.assertTrue(imports <= sys.stdlib_module_names, imports - sys.stdlib_module_names)


if __name__ == "__main__":
    unittest.main()
