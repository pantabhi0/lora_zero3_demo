"""Non-finite loss values (fp16 overflow, GradScaler-skipped) must not
poison reporting-layer means."""

import math
import unittest

import src.analyze as analyze
from src.analyze import last_window_mean
from src.metrics import loss_criterion_met


class TestLossCriterionMet(unittest.TestCase):
    def test_ignores_nonfinite_losses(self):
        losses = [float("nan")] + [1.0] * 9 + [0.5] * 10
        met, first_mean, last_mean, window = loss_criterion_met(losses)
        self.assertTrue(met)
        self.assertAlmostEqual(first_mean, 1.0)
        self.assertAlmostEqual(last_mean, 0.5)
        self.assertEqual(window, 2)

    def test_all_nonfinite_not_met(self):
        met, first_mean, last_mean, window = loss_criterion_met(
            [float("nan"), float("inf"), float("-inf")]
        )
        self.assertFalse(met)
        self.assertEqual(first_mean, 0.0)
        self.assertEqual(last_mean, 0.0)
        self.assertEqual(window, 0)


class TestAnalyzeFiniteMeans(unittest.TestCase):
    def test_last_window_mean_ignores_nonfinite(self):
        losses = [1.0] * 10 + [0.5] * 8 + [float("nan"), float("nan")]
        self.assertAlmostEqual(last_window_mean(losses), 0.5)

    def test_rolling_mean_ignores_nonfinite(self):
        rolling = analyze.rolling_mean([1.0, float("nan"), 1.0, 0.5], window=2)
        self.assertEqual(len(rolling), 4)
        self.assertTrue(math.isclose(rolling[0], 1.0))
        self.assertTrue(math.isclose(rolling[1], 1.0))
        self.assertTrue(math.isclose(rolling[2], 1.0))
        self.assertTrue(math.isclose(rolling[3], 0.75))


if __name__ == "__main__":
    unittest.main()
