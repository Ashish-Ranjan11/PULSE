import unittest

from src.control_network import (
    Network,
    make_trace,
    HORIZON,
    WIRE_BYTES,
    RATES
)

from src.compact_network import (
    CompactNetwork,
    packet_size
)

from src.byte_aware_policy import (
    offered_wire_kbps
)

from src.predictive_policy import offered_kbps


class ByteAwareTests(unittest.TestCase):

    def test_packet_sizes(self):

        self.assertEqual(packet_size(1), 50)
        self.assertEqual(packet_size(2), 63)
        self.assertEqual(packet_size(4), 89)

    def test_legacy_bandwidth_equivalence(self):

        for rate in RATES:

            for phase in (0, 45, 90, 135):

                self.assertAlmostEqual(
                    offered_kbps(phase, rate),

                    offered_wire_kbps(
                        phase, rate, WIRE_BYTES
                    )
                )

    def test_compact_bandwidth(self):

        self.assertAlmostEqual(
            offered_wire_kbps(0, 60, 63),
            30.24
        )

    def test_variable_size_outcome(self):

        trace = make_trace(8, 42)

        legacy = Network(trace)
        compact = CompactNetwork(trace)

        legacy.advance(60, 450)
        compact.advance(60, 450)

        a = legacy.outcome(60)
        b = compact.outcome(60)

        self.assertAlmostEqual(
            a["target_wire_bps"], 136320
        )

        self.assertAlmostEqual(
            b["target_wire_bps"], 30240
        )

    def test_fork_preserves_packet_size(self):

        trace = make_trace(8, 42)

        net = CompactNetwork(trace)

        net.advance(60, 450)

        child = net.fork()

        self.assertEqual(child.wire_bytes, 63)

        previous = net.t

        child.advance(30, HORIZON)

        self.assertEqual(net.t, previous)


if __name__ == "__main__":
    unittest.main()
