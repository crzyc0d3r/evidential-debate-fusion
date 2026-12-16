import io
from contextlib import redirect_stdout
from itertools import permutations
import json
import unittest
from unittest.mock import patch

from fusion.__main__ import CASES, run
from fusion.masses import Mass, fuse
from fusion.referee import rate
from fusion.trust import Opinion, adjust, debate


class MassTests(unittest.TestCase):
    def test_invalid_confidence(self):
        for bad in [(), (1,), (0.2, 0.9), (-0.1, 0.2), (0.1, float("nan")),
                    (float("inf"), 0), (True, 0), (0, "0")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Mass(bad)

    def test_frame_mismatch(self):
        with self.assertRaises(ValueError):
            Mass((0, 0)).combine(Mass((0, 0, 0)))

    def test_discount(self):
        mass = Mass((0.5, 0.25, 0)).discount(0.5, 0.5)
        self.assertEqual(mass.singletons, (0.125, 0.0625, 0))
        self.assertEqual(mass.ignorance, 0.8125)
        for factors in [(1.1, 0), (0, -1), (0, float("nan"))]:
            with self.assertRaises(ValueError):
                mass.discount(*factors)

    def test_vacuous_identity(self):
        neutral = Mass((0, 0))
        self.assertEqual(neutral.probabilities(), (0.5, 0.5))
        self.assertEqual(neutral.entropy(), 1.0)
        opinion = Mass((0.25, 0.5))
        self.assertEqual(neutral.combine(opinion), opinion)
        self.assertEqual(opinion.combine(neutral), opinion)
        self.assertEqual(opinion.probabilities(), (0.375, 0.625))

    def test_normalized_intersection(self):
        # Left and right contradict on 1/4, leaving three equal surviving terms.
        both = Mass((0.5, 0)).combine(Mass((0, 0.5)))
        for x in (*both.singletons, both.ignorance):
            self.assertAlmostEqual(x, 1 / 3)
        self.assertAlmostEqual(sum(both.probabilities()), 1.0)

    def test_total_and_near_total_conflict(self):
        left = Mass((1, 0))
        self.assertEqual(left.combine(Mass((0, 1))), Mass((0, 0)))
        self.assertEqual(left.combine(Mass((0, 1 - 1e-14))), left)

    def test_order_invariance(self):
        masses = [Mass((0.6, 0.1, 0.2)), Mass((0, 0.3, 0.3)), Mass((0.2, 0.5, 0))]
        baseline = fuse(masses, 3)
        for order in permutations(masses):
            result = fuse(order, 3)
            self.assertAlmostEqual(sum(result.probabilities()), 1.0)
            for actual, expected in zip(result.singletons, baseline.singletons):
                self.assertAlmostEqual(actual, expected)


class TrustTests(unittest.TestCase):
    def test_bounds_and_policy(self):
        self.assertEqual(adjust(0.5, -0.1, 0.8), 0.9)
        self.assertEqual(adjust(0.5, -0.1, 0.799), 0.45)
        self.assertEqual(adjust(0.5, 0, 1), 0.45)
        self.assertEqual(adjust(0.5, 0.01, 0.3), 0.55)
        self.assertEqual(adjust(0.9, -0.1, 1), 1)
        self.assertEqual(adjust(0.98, 1, 1), 1)
        self.assertEqual(adjust(0.01, -1, 0), 0)

    def test_counterfactual_entropy(self):
        panel = {"only": Opinion(Mass((1, 0)), 1)}
        result, updates = debate(panel)
        self.assertEqual(updates["only"].gain_bits, 1 - result.entropy())
        self.assertEqual(updates["only"].current, 0.55)

    def test_panel_consistency(self):
        with self.assertRaises(ValueError):
            debate({})
        with self.assertRaises(ValueError):
            debate({"a": Opinion(Mass((0, 1)), 1)}, {"b": 1})

    def test_minority_recovers(self):
        panel = {name: Opinion(Mass(values), quality)
                 for name, (values, quality, _) in CASES.items()}
        original = dict.fromkeys(panel, 0.5)
        first, changes = debate(panel, original)
        self.assertGreater(first.probabilities()[0], 0.5)
        self.assertLess(changes["scan"].gain_bits, 0)
        self.assertEqual(changes["scan"].current, 0.9)
        self.assertEqual(original, dict.fromkeys(panel, 0.5))
        self.assertEqual(debate(dict(reversed(panel.items()))), (first, changes))
        second, _ = debate(panel, {k: row.current for k, row in changes.items()})
        self.assertGreater(second.probabilities()[1], 0.82)

    @patch("fusion.referee.urlopen", side_effect=AssertionError("network access"))
    def test_demo_is_offline(self, request):
        trace = io.StringIO()
        with redirect_stdout(trace):
            run()
        request.assert_not_called()
        self.assertIn("Majority: available", trace.getvalue())
        self.assertIn("decision=sold out", trace.getvalue())


class RefereeTests(unittest.TestCase):
    @patch("fusion.referee.os.getenv", return_value=None)
    @patch("fusion.referee.urlopen")
    def test_missing_configuration(self, request, _env):
        with self.assertRaises(ValueError):
            rate("example")
        request.assert_not_called()

    @patch("fusion.referee.os.getenv", return_value="offline-placeholder")
    @patch("fusion.referee.urlopen")
    def test_mocked_api(self, request, _env):
        for text in ["0.86", "-0.1", "2", "true", "NaN", "incorrect"]:
            packet = {"status": "completed", "output": [{"type": "message",
                      "content": [{"type": "output_text", "text": text}]}]}
            request.return_value = io.BytesIO(json.dumps(packet).encode())
            if text == "0.86":
                self.assertEqual(rate("example"), 0.86)
                payload = json.loads(request.call_args.args[0].data)
                self.assertFalse(payload["store"])
            else:
                with self.assertRaises(ValueError):
                    rate("example")
