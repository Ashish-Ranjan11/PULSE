import unittest
import numpy as np

from scripts.calibrate_stage4c import (
    calibration_error,
    interval_bounds,
    interval_metrics,
    bootstrap_difference,
)


class UncertaintyTests(unittest.TestCase):

    def test_perfect_calibration(self):

        y = np.array([0, 0, 1, 1])
        p = np.array([0, 0, 1, 1])

        error, _ = calibration_error(y, p)

        self.assertAlmostEqual(error, 0)

    def test_interval_coverage(self):

        y = np.array([10, 20, 30, 40])
        lower = np.array([5, 15, 25, 45])
        upper = np.array([15, 25, 35, 50])

        result = interval_metrics(y, lower, upper)

        self.assertEqual(result["coverage"], .75)

    def test_quantile_crossing(self):

        lower, upper = interval_bounds(
            np.array([30, 10]),
            np.array([20, 40])
        )

        self.assertTrue(np.all(lower <= upper))

    def test_bootstrap_improvement(self):

        groups = np.array([0, 0, 1, 1])

        y = np.array([10, 20, 30, 40])

        result = bootstrap_difference(
            groups,
            y,
            y,
            y + 10,
            "mae",
            repetitions=50
        )

        self.assertAlmostEqual(
            result["ci95_lower"], 10
        )

        self.assertAlmostEqual(
            result["ci95_upper"], 10
        )


if __name__ == "__main__":
    unittest.main()
