import math
import unittest

from src.compact_protocol import (
    encode_compact,
    decode_compact,
    encode_snapshot_for,
    decode_arena_snapshot,
    wire_size,
)

from src.control_network import HZ
from scripts.live_arena import Peer


class CompactProtocolTests(unittest.TestCase):

    def setUp(self):

        self.players = {
            1: (2.1234, 3.4567, 1.2345, -2.1234),
            2: (6.1234, 4.5678, -1.2345, 2.1234),
        }

        self.acks = {1: 100, 2: 200}

    def test_packet_size(self):

        packet = encode_compact(
            180, self.players, self.acks
        )

        self.assertEqual(len(packet), 35)
        self.assertEqual(wire_size(packet), 63)

    def test_quantization_accuracy(self):

        packet = encode_compact(
            180, self.players, self.acks
        )

        tick, players, acks = decode_compact(packet)

        self.assertEqual(tick, 180)
        self.assertEqual(acks, self.acks)

        for player in self.players:

            for a, b in zip(
                self.players[player],
                players[player]
            ):

                self.assertLessEqual(
                    abs(a-b), .000500001
                )

    def test_missing_acknowledgement(self):

        packet = encode_compact(
            180, self.players
        )

        self.assertEqual(
            decode_compact(packet)[2],
            {}
        )

    def test_truncated_packet(self):

        packet = encode_compact(
            180, self.players
        )

        with self.assertRaises(ValueError):
            decode_compact(packet[:-1])

    def test_invalid_coordinates(self):

        with self.assertRaises(ValueError):

            encode_compact(
                180,
                {1: (-1, 2, 0, 0)}
            )

    def test_nonfinite_state(self):

        with self.assertRaises(ValueError):

            encode_compact(
                180,
                {1: (math.nan, 2, 0, 0)}
            )

    def test_dual_protocol(self):

        for encoding, size in [
            ("legacy", 284),
            ("compact", 63)
        ]:

            packet = encode_snapshot_for(
                encoding,
                180,
                self.players,
                self.acks
            )

            tick, players, acks = (
                decode_arena_snapshot(packet)
            )

            self.assertEqual(tick, 180)
            self.assertEqual(acks, self.acks)
            self.assertEqual(wire_size(packet), size)

    def test_variable_queue_accounting(self):

        for encoding, size in [
            ("legacy", 284),
            ("compact", 63)
        ]:

            peer = Peer(
                1,
                ("127.0.0.1", 9999),
                "fixed_60"
            )

            peer.phase = HZ-60

            packet = encode_snapshot_for(
                encoding,
                0,
                self.players,
                self.acks
            )

            trace = [(0.0, 0, False)]

            peer.transport(None, trace, packet)

            self.assertEqual(peer.sent, 1)

            self.assertEqual(
                peer.offered_wire_bytes,
                size
            )

            self.assertEqual(
                peer.queue_bytes,
                size
            )


if __name__ == "__main__":
    unittest.main()
