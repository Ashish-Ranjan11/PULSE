import unittest

from src.dynamic_network import simulate_session, PROFILES


class DynamicTests(unittest.TestCase):

    def test_invariants(self):

        rows = list(
            simulate_session(0, 6000, seed=42)
        )

        self.assertEqual(len(rows), 6000)

        self.assertEqual(
            {r["network_state"] for r in rows},
            set(PROFILES)
        )

        for i, r in enumerate(rows):

            self.assertEqual(r["seq"], i)

            self.assertAlmostEqual(
                r["sent_ms"],
                i * 1000 / 60
            )

            self.assertEqual(
                r["lost"],
                int(r["arrival_ms"] is None)
            )

            self.assertTrue(
                0 <= r["queue_bytes"] <= 12000
            )

            if not r["lost"]:
                self.assertGreaterEqual(
                    r["arrival_ms"],
                    r["sent_ms"]
                )

    def test_reproducibility(self):

        self.assertEqual(
            list(simulate_session(0, 600, seed=42)),
            list(simulate_session(0, 600, seed=42))
        )

        self.assertNotEqual(
            list(simulate_session(0, 600, seed=42)),
            list(simulate_session(0, 600, seed=43))
        )

    def test_invalid(self):

        with self.assertRaises(ValueError):
            list(simulate_session(0, hz=0))


if __name__ == "__main__":
    unittest.main()
