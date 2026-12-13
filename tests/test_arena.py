import math
import unittest

from src.arena_protocol import (
    encode_world, decode_world,
    encode_input, decode_input,
    encode_welcome, decode_welcome,
)

from src.arena_world import (
    move, estimate, WIDTH, SPEED
)

from scripts.live_arena import Peer


class ArenaTests(unittest.TestCase):

    def test_world_roundtrip(self):

        players = {
            1: (2.0, 4.0, 1.0, 0.0),
            2: (6.0, 2.0, 0.0, -1.0),
        }

        packet = encode_world(100, players)

        self.assertEqual(len(packet), 256)

        self.assertEqual(
            decode_world(packet),
            (100, players)
        )

    def test_input_roundtrip(self):

        self.assertEqual(
            decode_input(
                encode_input(50, 1, -1)
            ),
            (50, 1, -1)
        )

    def test_welcome_roundtrip(self):

        values = (2, 123456789, 10800)

        self.assertEqual(
            decode_welcome(
                encode_welcome(*values)
            ),
            values
        )

    def test_diagonal_speed(self):

        state = move(
            (5.0, 4.0, 0, 0),
            (1, 1)
        )

        self.assertAlmostEqual(
            math.hypot(state[2], state[3]),
            SPEED
        )

    def test_world_boundary(self):

        state = move(
            (WIDTH, 4.0, 0, 0),
            (1, 0)
        )

        self.assertEqual(state[0], WIDTH)
        self.assertEqual(state[2], 0)

    def test_bounded_extrapolation(self):

        position = estimate(
            (2.0, 3.0, 3.0, 0),
            0, 1800
        )

        self.assertEqual(
            position,
            (2.75, 3.0)
        )

    def test_reordered_input_ignored(self):

        peer = Peer(
            1, ("127.0.0.1", 9877),
            "fixed_20"
        )

        peer.accept_input(
            encode_input(10, 1, 0),
            100
        )

        peer.accept_input(
            encode_input(9, -1, 0),
            101
        )

        self.assertEqual(
            peer.direction,
            (1, 0)
        )


if __name__ == "__main__":
    unittest.main()
