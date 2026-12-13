import unittest

from src.control_network import (
    Network,
    make_trace,
    RATES,
    HORIZON,
)

from src.udp_protocol import (
    encode_snapshot,
    decode_snapshot,
    encode_report,
    decode_report,
)

from src.game_state import (
    world_state,
    reconstruction_errors,
)

from src.udp_testbed import run


class UDPTestbedTests(unittest.TestCase):

    def test_snapshot_roundtrip(self):

        values = (
            100, 1.5, -2.5, 3.0, 4.0
        )

        packet = encode_snapshot(*values)

        self.assertEqual(len(packet), 256)

        self.assertEqual(
            decode_snapshot(packet),
            values
        )

    def test_report_roundtrip(self):

        values = (100, 80, 30, 2, 95)

        self.assertEqual(
            decode_report(
                encode_report(*values)
            ),
            values
        )

    def test_invalid_packet(self):

        with self.assertRaises(ValueError):

            decode_snapshot(b"invalid")

    def test_exact_position(self):

        snapshot = (
            100, *world_state(100)
        )

        self.assertEqual(
            reconstruction_errors(
                snapshot, 100
            ),
            (0.0, 0.0)
        )

    def test_udp_simulator_equivalence(self):

        trace = make_trace(8, 42)

        reference = Network(trace)

        reference.advance(60, 450)

        expected_features = []
        expected_ages = []

        index = 0

        while (
            reference.t + HORIZON
            <= len(trace)
        ):

            expected_features.append(
                reference.features()
            )

            rate = RATES[
                index % len(RATES)
            ]

            now = reference.t

            reference.advance(
                rate, HORIZON
            )

            expected_ages.extend([
                r[1] for r in reference.reports
                if r[0] > now
            ])

            index += 1

        observed_features = []

        def policy(features):

            index = len(observed_features)

            observed_features.append(features)

            return RATES[
                index % len(RATES)
            ]

        result, actual_ages = run(
            trace, policy
        )

        self.assertEqual(
            expected_features,
            observed_features
        )

        self.assertEqual(
            expected_ages,
            actual_ages
        )


if __name__ == "__main__":
    unittest.main()
