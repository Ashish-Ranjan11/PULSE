import unittest
import numpy as np

from src.control_network import (
    Network,
    RATES,
    HZ,
)

from src.predictive_policy import (
    offered_kbps,
    candidate_matrix,
    select_action,
    reactive_policy,
    aimd_policy,
)

from scripts.benchmark_closed_loop import (
    paired_bootstrap,
)


class PredictivePolicyTests(unittest.TestCase):

    def test_bandwidth_accounting(self):

        net = Network(
            ((10000, 0, False),)*900
        )

        net.advance(45, 450)

        for rate in RATES:

            actual = (
                net.outcome(rate)["target_wire_bps"]
                / 1000
            )

            expected = offered_kbps(
                net.phase, rate
            )

            self.assertAlmostEqual(
                actual, expected
            )

    def test_lowest_cost_selected(self):

        action = select_action(
            np.zeros(len(RATES)),
            np.array(RATES)*2.272,
            previous=60
        )

        self.assertEqual(action, 15)

    def test_risk_penalty(self):

        upper = np.array([
            500, 500, 500, 500, 100, 500
        ])

        action = select_action(
            np.zeros(len(RATES)),
            np.zeros(len(RATES)),
            previous=60,
            upper=upper
        )

        self.assertEqual(action, 60)

    def test_feature_matrix(self):

        state = {
            "reported_aoi_ms": 100,
            "future_secret": 9999,
        }

        matrix = candidate_matrix(
            state,
            ["reported_aoi_ms", "action_hz"]
        )

        self.assertEqual(
            matrix.shape, (6, 2)
        )

        self.assertTrue(
            np.all(matrix[:, 0] == 100)
        )

        self.assertEqual(
            list(matrix[:, 1]), list(RATES)
        )

    def test_reactive(self):

        state = {
            "reported_aoi_ms": 300,
            "reported_silence_ms": 100,
        }

        self.assertEqual(
            reactive_policy(state), 20
        )

    def test_aimd(self):

        state = {
            "previous_rate": 60,
            "reported_aoi_ms": 300,
            "reported_silence_ms": 100,
        }

        self.assertEqual(
            aimd_policy(state), 30
        )

    def test_paired_bootstrap(self):

        result = paired_bootstrap(
            [90, 190, 290],
            [100, 200, 300],
            repetitions=100
        )

        self.assertAlmostEqual(
            result["mean_cost_reduction"], 10
        )

        self.assertAlmostEqual(
            result["ci95_lower"], 10
        )

        self.assertAlmostEqual(
            result["ci95_upper"], 10
        )


if __name__ == "__main__":
    unittest.main()
