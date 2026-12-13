import unittest

from src.control_network import make_trace

from src.stress_network import stress_trace

from src.policy_ablation import threshold_policy


class RobustnessTests(unittest.TestCase):

    def test_iid_unchanged(self):

        self.assertEqual(
            stress_trace(20, 42, "iid"),
            make_trace(20, 42)
        )

    def test_stress_reproducibility(self):

        self.assertEqual(
            stress_trace(20, 42, "combined"),
            stress_trace(20, 42, "combined")
        )

    def test_capacity_collapse(self):

        original = make_trace(20, 42)

        modified = stress_trace(
            20, 42, "capacity_collapse"
        )

        self.assertEqual(
            len(original), len(modified)
        )

        self.assertTrue(
            all(
                b[0] <= a[0]
                for a, b in zip(original, modified)
            )
        )

        self.assertTrue(
            any(
                b[0] < a[0]
                for a, b in zip(original, modified)
            )
        )

    def test_burst_loss(self):

        original = make_trace(20, 42)

        modified = stress_trace(
            20, 42, "burst_loss"
        )

        self.assertTrue(
            all(
                not a[2] or b[2]
                for a, b in zip(original, modified)
            )
        )

        self.assertGreater(
            sum(p[2] for p in modified),
            sum(p[2] for p in original)
        )

    def test_threshold_policy(self):

        state = {
            "reported_aoi_ms": 200,
            "previous_rate": 30,
        }

        self.assertEqual(
            threshold_policy(state, 100), 20
        )

        state["reported_aoi_ms"] = 40

        self.assertEqual(
            threshold_policy(state, 100), 30
        )

    def test_hysteresis(self):

        state = {
            "reported_aoi_ms": 105,
            "previous_rate": 30,
        }

        self.assertEqual(
            threshold_policy(
                state, 100, 25
            ),
            30
        )

        state["previous_rate"] = 20

        self.assertEqual(
            threshold_policy(
                state, 100, 25
            ),
            20
        )


if __name__ == "__main__":
    unittest.main()
