"""Classification metrics with a fixed class order."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Return the k best class indices per row. Ties keep the frozen label order."""
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def evaluate(
    truth: Sequence[int], scores: np.ndarray, labels: Sequence[str]
) -> dict[str, Any]:
    """Score predictions. Macro F1 is the unweighted mean over all given labels."""
    actual = np.asarray(truth)
    predicted = top_k(scores, 1)[:, 0]
    classes = range(len(labels))
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=classes, zero_division=0
    )
    matrix = confusion_matrix(actual, predicted, labels=classes)
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = matrix / np.maximum(row_totals, 1)
    return {
        "rows": len(actual),
        "macro_f1": _round(f1.mean()),
        "weighted_f1": _round(np.average(f1, weights=support)),
        "accuracy": _round((actual == predicted).mean()),
        "top_3_accuracy": _round((top_k(scores, 3) == actual[:, None]).any(axis=1).mean()),
        "per_label": {
            label: {
                "precision": _round(precision[i]),
                "recall": _round(recall[i]),
                "f1": _round(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "zero_support_labels": [labels[i] for i in classes if support[i] == 0],
        # Rows are actual labels, columns are predictions, both in label order.
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_by_row": [[_round(x) for x in row] for row in normalized],
    }


def _round(value: float) -> float:
    return round(float(value), 4)
