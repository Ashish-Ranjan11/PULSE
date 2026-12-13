import unittest
from pulse import simulate


class TestNetworkSimulator(unittest.TestCase):

    def test_packet_count(self):
        rows = list(simulate(600, 60, 80, 35, 0.05, 42))
        self.assertEqual(len(rows), 600)

    def test_zero_packet_loss(self):
        rows = list(simulate(100, 60, 20, 0, 0, 42))
        self.assertTrue(all(t is not None for _, _, t in rows))

    def test_complete_packet_loss(self):
        rows = list(simulate(100, 60, 20, 0, 1, 42))
        self.assertTrue(all(t is None for _, _, t in rows))

    def test_fixed_latency(self):
        rows = list(simulate(100, 60, 80, 0, 0, 42))
        for _, sent, arrival in rows:
            self.assertAlmostEqual(arrival - sent, 80)

    def test_nonnegative_latency(self):
        rows = list(simulate(1000, 60, 10, 100, 0, 42))
        for _, sent, arrival in rows:
            self.assertGreaterEqual(arrival, sent)

    def test_reproducibility(self):
        a = list(simulate(600, 60, 80, 35, 0.05, 42))
        b = list(simulate(600, 60, 80, 35, 0.05, 42))
        self.assertEqual(a, b)

    def test_transmission_frequency(self):
        rows = list(simulate(100, 60, 20, 0, 0, 42))
        for i in range(1, len(rows)):
            interval = rows[i][1] - rows[i-1][1]
            self.assertAlmostEqual(interval, 1000 / 60)

    def test_sequence_order(self):
        rows = list(simulate(100, 60, 20, 5, 0.1, 42))
        self.assertEqual(
            [seq for seq, _, _ in rows],
            list(range(100))
        )


if __name__ == "__main__":
    unittest.main()
