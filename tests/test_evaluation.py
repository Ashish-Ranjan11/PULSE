import unittest
import numpy as np

from scripts.train_stage4 import (
    at_threshold,
    ranking,
    regression_metrics,
    best_f1,
    onset_threshold,
)


class EvaluationTests(unittest.TestCase):

    def test_perfect_classifier(self):

        y = np.array([0, 0, 1, 1])
        scores = np.array([.1, .2, .8, .9])

        result = at_threshold(y, scores, .5)

        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["f1"], 1)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["fn"], 0)

    def test_confusion_matrix(self):

        y = np.array([0, 0, 1, 1])
        scores = np.array([.1, .8, .2, .9])

        result = at_threshold(y, scores, .5)

        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["tn"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)

    def test_ranking(self):

        y = np.array([0, 0, 1, 1])
        scores = np.array([.1, .2, .8, .9])

        result = ranking(y, scores)

        self.assertEqual(result["ap"], 1)
        self.assertEqual(result["roc_auc"], 1)

    def test_regression(self):

        y = np.array([10, 20, 30])
        pred = np.array([20, 30, 40])

        result = regression_metrics(y, pred)

        self.assertEqual(result["mae_ms"], 10)
        self.assertEqual(result["rmse_ms"], 10)

    def test_threshold_selection(self):

        y = np.array([0, 0, 1, 1])
        scores = np.array([.1, .2, .8, .9])

        threshold = best_f1(y, scores)

        result = at_threshold(
            y, scores, threshold
        )

        self.assertEqual(result["f1"], 1)

    def test_false_alarm_constraint(self):

        y = np.array([0, 0, 1, 1])
        scores = np.array([.1, .6, .7, .9])

        threshold = onset_threshold(
            y, scores, cap=.05
        )

        result = at_threshold(
            y, scores, threshold
        )

        self.assertLessEqual(
            result["false_alarm_rate"], .05
        )

        self.assertEqual(result["recall"], 1)


if __name__ == "__main__":
    unittest.main()
