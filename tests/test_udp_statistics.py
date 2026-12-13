import unittest

from scripts.benchmark_udp_multi import paired_ci


class UDPStatisticsTests(unittest.TestCase):

    def test_positive_improvement(self):

        r = paired_ci(
            [100, 200, 300],
            [90, 190, 290]
        )

        self.assertAlmostEqual(
            r["absolute_improvement"], 10
        )

        self.assertAlmostEqual(
            r["relative_improvement_pct"], 5
        )

        self.assertAlmostEqual(
            r["ci95_lower"], 10
        )

        self.assertEqual(r["win_rate"], 1)

    def test_negative_improvement(self):

        r = paired_ci(
            [100, 100, 100],
            [110, 110, 110]
        )

        self.assertEqual(
            r["absolute_improvement"], -10
        )

        self.assertEqual(r["win_rate"], 0)

    def test_identical_policies(self):

        r = paired_ci(
            [100, 200, 300],
            [100, 200, 300]
        )

        self.assertEqual(
            r["absolute_improvement"], 0
        )

        self.assertEqual(
            r["ci95_upper"], 0
        )


if __name__ == "__main__":
    unittest.main()
