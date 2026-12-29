import unittest

import numpy as np

from supportiq.ml.metrics import evaluate, top_k
from supportiq.ml.templates import matches_training_template


class MetricsTests(unittest.TestCase):
    def test_hand_computed_example(self):
        # Actual: A A A B, predicted: A A B B.
        scores = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])
        result = evaluate([0, 0, 0, 1], scores, ["A", "B"])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["confusion_matrix"], [[2, 1], [0, 1]])
        self.assertEqual(result["confusion_matrix_by_row"][0], [0.6667, 0.3333])
        self.assertEqual(
            result["per_label"]["A"],
            {"precision": 1.0, "recall": 0.6667, "f1": 0.8, "support": 3},
        )
        self.assertEqual(result["per_label"]["B"]["f1"], 0.6667)
        self.assertEqual(result["macro_f1"], 0.7333)
        self.assertEqual(result["weighted_f1"], 0.7667)

    def test_majority_prediction_has_high_accuracy_but_low_macro_f1(self):
        scores = np.tile([1.0, 0.0], (10, 1))
        result = evaluate([0] * 9 + [1], scores, ["A", "B"])
        self.assertEqual(result["accuracy"], 0.9)
        self.assertEqual(result["macro_f1"], 0.4737)

    def test_label_without_support_is_reported_and_kept_in_the_mean(self):
        scores = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        result = evaluate([0, 1], scores, ["A", "B", "C"])
        self.assertEqual(result["zero_support_labels"], ["C"])
        self.assertEqual(result["macro_f1"], 0.6667)

    def test_top_3_and_ties(self):
        scores = np.array([[0.1, 0.4, 0.3, 0.2], [0.25, 0.25, 0.25, 0.25]])
        self.assertEqual(top_k(scores, 3).tolist(), [[1, 2, 3], [0, 1, 2]])
        self.assertEqual(evaluate([0, 2], scores, list("ABCD"))["top_3_accuracy"], 0.5)


class TemplateTests(unittest.TestCase):
    def test_flags_reused_wording_only(self):
        template = "this account was opened without my knowledge and must be removed now"
        texts = [
            template.upper() + " [REDACTED] 123",
            "a completely different story about a lost card and a slow bank reply",
            "",
        ]
        self.assertEqual(
            matches_training_template(texts, [template]), [True, False, False]
        )
