import unittest

from src.guarded_policy import GuardedPolicy


def telemetry(age):

    return {
        "reported_aoi_ms": age,
        "reported_silence_ms": age,
        "w500_aoi_max": age
    }


class GuardedPolicyTests(unittest.TestCase):

    def setUp(self):

        self.policy = GuardedPolicy(
            optimistic=lambda s: 90,
            conservative=lambda s: 60,
            threshold=150,
            recovery_windows=2,
            rate_cap=45
        )

    def test_healthy_network(self):

        self.assertEqual(
            self.policy.choose(telemetry(50)),
            90
        )

    def test_guard_activation(self):

        self.assertEqual(
            self.policy.choose(telemetry(200)),
            45
        )

        self.assertTrue(self.policy.guarded)

    def test_recovery_hysteresis(self):

        self.policy.choose(telemetry(200))

        self.assertEqual(
            self.policy.choose(telemetry(50)),
            45
        )

        self.assertEqual(
            self.policy.choose(telemetry(50)),
            90
        )

        self.assertFalse(self.policy.guarded)

    def test_recovery_reset(self):

        self.policy.choose(telemetry(200))
        self.policy.choose(telemetry(50))
        self.policy.choose(telemetry(130))

        self.assertEqual(
            self.policy.choose(telemetry(50)),
            45
        )

    def test_recent_degradation(self):

        state = telemetry(50)

        state["w500_aoi_max"] = 300

        self.assertEqual(
            self.policy.choose(state),
            45
        )

    def test_transition_count(self):

        self.policy.choose(telemetry(200))
        self.policy.choose(telemetry(50))
        self.policy.choose(telemetry(50))

        self.assertEqual(
            self.policy.transitions,
            2
        )


if __name__ == "__main__":
    unittest.main()
