import unittest

from src.snapshot_buffer import SnapshotBuffer

from src.control_network import HZ


class SnapshotBufferTests(unittest.TestCase):

    def test_empty_buffer(self):

        b = SnapshotBuffer()

        self.assertIsNone(
            b.sample(1, 100)
        )

    def test_exact_snapshot(self):

        b = SnapshotBuffer()

        b.push(100, {
            1: (2, 3, 0, 0)
        })

        self.assertEqual(
            b.sample(1, 100),
            (2, 3, "exact")
        )

    def test_linear_interpolation(self):

        b = SnapshotBuffer()

        b.push(100, {
            1: (2, 3, 0, 0)
        })

        b.push(200, {
            1: (4, 5, 0, 0)
        })

        self.assertEqual(
            b.sample(1, 150),
            (3, 4, "interpolated")
        )

    def test_stale_snapshot_rejected(self):

        b = SnapshotBuffer()

        b.push(200, {
            1: (2, 3, 0, 0)
        })

        self.assertFalse(
            b.push(100, {
                1: (4, 5, 0, 0)
            })
        )

    def test_bounded_extrapolation(self):

        b = SnapshotBuffer()

        b.push(0, {
            1: (2, 3, 3, 0)
        })

        result = b.sample(1, HZ*10)

        self.assertEqual(
            result,
            (2.75, 3, "extrapolated")
        )

    def test_buffer_capacity(self):

        b = SnapshotBuffer(capacity=2)

        for t in range(3):

            b.push(t, {
                1: (2, 3, 0, 0)
            })

        self.assertEqual(
            len(b.snapshots), 2
        )

        self.assertIsNone(
            b.sample(1, 0)
        )

    def test_missing_player(self):

        b = SnapshotBuffer()

        b.push(100, {
            1: (2, 3, 0, 0)
        })

        self.assertIsNone(
            b.sample(2, 100)
        )


if __name__ == "__main__":
    unittest.main()
