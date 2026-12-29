import unittest

import numpy as np

from supportiq.ml.selection import THRESHOLDS, choose_champion, choose_threshold, review_at


def two_class_scores(top: list[float]) -> np.ndarray:
    """Every row predicts class 0 with the given score."""
    return np.array([[score, 1 - score] for score in top])


class ChampionTests(unittest.TestCase):
    def test_simpler_model_wins_within_the_tolerance(self):
        self.assertEqual(choose_champion({"M1": 0.75, "M2": 0.76, "M3": 0.755}), "M1")
        self.assertEqual(choose_champion({"M1": 0.7499, "M2": 0.76, "M3": 0.755}), "M2")
        self.assertEqual(choose_champion({"M1": 0.70, "M2": 0.70, "M3": 0.72}), "M3")


class ThresholdTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual((THRESHOLDS[0], THRESHOLDS[-1], len(THRESHOLDS)), (0.4, 0.9, 11))

    def test_highest_coverage_that_meets_the_target(self):
        # 200 rows at 0.95 (all right), 100 at 0.72 (80% right), 100 at 0.55 (all wrong).
        scores = two_class_scores([0.95] * 200 + [0.72] * 100 + [0.55] * 100)
        truth = np.array([0] * 200 + [0] * 80 + [1] * 20 + [1] * 100)
        result = choose_threshold(truth, scores)
        self.assertEqual(result["selected"], 0.6)
        chosen = review_at(truth, scores, 0.6)
        self.assertEqual(chosen["accepted"], 300)
        self.assertEqual(chosen["review_rate"], 0.25)
        self.assertEqual(chosen["accepted_accuracy"], 0.9333)

    def test_too_few_accepted_rows_do_not_qualify(self):
        scores = two_class_scores([0.95] * 99 + [0.55] * 100)
        truth = np.array([0] * 99 + [1] * 100)
        self.assertIsNone(choose_threshold(truth, scores)["selected"])

    def test_accuracy_is_undefined_without_accepted_rows(self):
        result = review_at(np.array([0]), two_class_scores([0.6]), 0.9)
        self.assertIsNone(result["accepted_accuracy"])
        self.assertEqual(result["review_rate"], 1.0)
