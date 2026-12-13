import unittest
import numpy as np
import pandas as pd

from scripts.evaluate_stage4b import event_metrics


class EventEvaluationTests(unittest.TestCase):

    def setUp(self):

        self.frame = pd.DataFrame({
            "session_id": [0] * 10,
            "time_ms": np.arange(10) * 100,
            "current_aoi": [
                50, 60, 70, 80, 90,
                120, 150, 300, 350, 100
            ],
        })

    def test_event_detection(self):

        scores = np.zeros(10)
        scores[4] = .9
        scores[5] = .9
        scores[6] = .9

        result = event_metrics(
            self.frame, scores, .5, 250, 500
        )

        self.assertEqual(result["events"], 1)
        self.assertEqual(result["detected"], 1)
        self.assertEqual(result["warning_windows"], 3)
        self.assertEqual(result["median_lead_ms"], 300)

    def test_missed_event(self):

        scores = np.zeros(10)

        result = event_metrics(
            self.frame, scores, .5, 250, 500
        )

        self.assertEqual(result["missed"], 1)
        self.assertEqual(result["event_recall"], 0)

    def test_warning_after_onset_not_counted(self):

        scores = np.zeros(10)
        scores[7] = .99

        result = event_metrics(
            self.frame, scores, .5, 250, 500
        )

        self.assertEqual(result["detected"], 0)
        self.assertEqual(result["warning_windows"], 0)


if __name__ == "__main__":
    unittest.main()
