import unittest

from src.client_prediction import LocalPrediction

from src.arena_world import SPEED
from src.control_network import HZ

from src.arena_protocol import (
    encode_world,
    decode_world,
    decode_world_acks
)


class PredictionTests(unittest.TestCase):

    def test_prediction_without_snapshot(self):

        predictor = LocalPrediction()

        self.assertIsNone(
            predictor.position(100)
        )

    def test_local_movement(self):

        predictor = LocalPrediction()

        predictor.reconcile(
            0, (2, 3, 0, 0)
        )

        predictor.record(
            0, 1, (1, 0)
        )

        x, y = predictor.position(HZ)

        self.assertAlmostEqual(x, 2+SPEED)
        self.assertAlmostEqual(y, 3)

    def test_authoritative_correction(self):

        predictor = LocalPrediction()

        predictor.reconcile(
            0, (2, 3, 0, 0)
        )

        predictor.record(
            0, 1, (1, 0)
        )

        predictor.reconcile(
            HZ, (4, 3, 0, 0), ack=1
        )

        self.assertEqual(
            predictor.position(HZ),
            (4, 3)
        )

        self.assertEqual(predictor.ack, 1)

    def test_stale_snapshot_rejected(self):

        predictor = LocalPrediction()

        predictor.reconcile(
            100, (2, 3, 0, 0)
        )

        self.assertFalse(
            predictor.reconcile(
                99, (8, 8, 0, 0)
            )
        )

    def test_acknowledgements(self):

        players = {
            1: (2, 3, 0, 0),
            2: (4, 3, 0, 0)
        }

        packet = encode_world(
            100, players, {1: 42, 2: 36}
        )

        self.assertEqual(len(packet), 256)

        self.assertEqual(
            decode_world(packet),
            (100, players)
        )

        self.assertEqual(
            decode_world_acks(packet),
            {1: 42, 2: 36}
        )


if __name__ == "__main__":
    unittest.main()
