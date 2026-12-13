import unittest

from src.telemetry import (
    FEATURES,
    prepare_arrivals,
    sample_receiver,
    build_examples,
)


def packet(seq, sent, arrival):
    return {
        "seq": seq,
        "sent_ms": sent,
        "arrival_ms": arrival,
    }


class TelemetryTests(unittest.TestCase):

    def test_age_of_information(self):

        rows = [
            packet(0, 0, 50),
            packet(1, 100, 150),
        ]

        events = prepare_arrivals(rows)
        snapshots = sample_receiver(events, 400)

        self.assertEqual(
            snapshots[2]["current_aoi"],
            100
        )

    def test_stale_packet_does_not_replace_new_state(self):

        rows = [
            packet(0, 0, 250),
            packet(1, 100, 150),
        ]

        events = prepare_arrivals(rows)
        snapshots = sample_receiver(events, 400)

        self.assertEqual(events[-1][-1], 1)

        self.assertEqual(
            snapshots[3]["current_aoi"],
            200
        )

    def test_future_arrivals_cannot_change_inputs(self):

        original = [
            packet(i, i * 50, i * 50 + 20)
            for i in range(80)
        ]

        modified = [
            dict(row)
            for row in original
        ]

        for row in modified:
            if row["arrival_ms"] > 2000:
                row["arrival_ms"] += 400

        a = list(build_examples(original, 4000))[0]
        b = list(build_examples(modified, 4000))[0]

        self.assertEqual(a["time_ms"], 2000)

        for key in FEATURES:
            self.assertEqual(
                a[key],
                b[key],
                msg=f"Leakage detected: {key}"
            )

        self.assertNotEqual(
            a["target_max_aoi"],
            b["target_max_aoi"]
        )

    def test_hidden_variables_not_used(self):

        rows = [
            packet(i, i * 50, i * 50 + 20)
            for i in range(80)
        ]

        modified = [
            dict(
                row,
                network_state="congested",
                burst_bad=1,
                lost=1,
                queue_bytes=9999
            )
            for row in rows
        ]

        self.assertEqual(
            list(build_examples(rows, 4000)),
            list(build_examples(modified, 4000))
        )

    def test_no_arrivals(self):

        rows = [
            packet(0, 0, None)
        ]

        result = list(build_examples(rows, 4000))[0]

        self.assertEqual(result["current_aoi"], 2000)
        self.assertEqual(result["has_received"], 0)
        self.assertEqual(result["target_max_aoi"], 2500)

    def test_sample_count(self):

        rows = [
            packet(i, i * 50, i * 50 + 20)
            for i in range(80)
        ]

        samples = list(build_examples(rows, 4000))

        self.assertEqual(len(samples), 15)

    def test_feature_count(self):
        self.assertEqual(len(FEATURES), 29)


if __name__ == "__main__":
    unittest.main()
