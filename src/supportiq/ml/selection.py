"""Validation-only decisions: tuning, champion choice and review threshold."""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

from supportiq.data.split import SEED
from supportiq.ml.embeddings import Encoder, embed
from supportiq.ml.train import LOGISTIC, TFIDF, XGBOOST, load_training_data

# Small grids around the starting configuration, which comes first in each.
LOGISTIC_GRID: tuple[dict[str, Any], ...] = tuple(
    {"C": c, "class_weight": weight}
    for weight in (None, "balanced")
    for c in (1.0, 3.0, 10.0)
)
XGBOOST_GRID: tuple[dict[str, Any], ...] = tuple(
    {"n_estimators": rounds, "class_weight": weight, "windows": windows}
    for windows in (1, 4)
    for weight in (None, "balanced")
    for rounds in (200, 500)
)

# From simplest and fastest to most complex.
CANDIDATES = ("M1", "M2", "M3")
CHAMPION_TOLERANCE = 0.01

THRESHOLDS = tuple(round(0.40 + 0.05 * step, 2) for step in range(11))
TARGET_ACCURACY = 0.90
MINIMUM_ACCEPTED = 100


def tune(data_dir: Path, cache_dir: Path, encoder: Encoder) -> dict[str, Any]:
    """Score both grids by validation macro F1. The best setting is chosen per model."""
    import xgboost

    data = load_training_data(data_dir)

    def macro_f1(predicted: np.ndarray) -> float:
        labels = range(len(data.labels))
        score = f1_score(
            data.validation_y, predicted, labels=labels, average="macro", zero_division=0
        )
        return round(float(score), 4)

    vectorizer = TfidfVectorizer(**TFIDF)
    train_x = vectorizer.fit_transform(data.train_texts)
    validation_x = vectorizer.transform(data.validation_texts)
    logistic = []
    for setting in LOGISTIC_GRID:
        model = LogisticRegression(**{**LOGISTIC, **setting}).fit(train_x, data.train_y)
        logistic.append({**setting, "macro_f1": macro_f1(model.predict(validation_x))})

    vectors = {
        windows: (
            embed(encoder, data.train_texts, windows, cache_dir),
            embed(encoder, data.validation_texts, windows, cache_dir),
        )
        for windows in sorted({setting["windows"] for setting in XGBOOST_GRID})
    }

    def try_boosted(setting: Mapping[str, Any]) -> dict[str, Any]:
        train_vectors, validation_vectors = vectors[setting["windows"]]
        classifier = xgboost.XGBClassifier(
            **{**XGBOOST, "n_estimators": setting["n_estimators"]}, random_state=SEED
        )
        weights = compute_sample_weight(setting["class_weight"], data.train_y)
        classifier.fit(train_vectors, data.train_y, sample_weight=weights)
        return {**setting, "macro_f1": macro_f1(classifier.predict(validation_vectors))}

    # Each fit uses four threads, so a few can share the processor.
    workers = max(1, (os.cpu_count() or 1) // XGBOOST["n_jobs"])
    boosted = Parallel(n_jobs=workers, prefer="threads")(
        delayed(try_boosted)(setting) for setting in XGBOOST_GRID
    )

    return {
        "evaluated_on": "validation",
        "dataset_fingerprint": data.manifest["dataset_fingerprint"],
        "M1": {"tried": logistic, "selected": _best(logistic)},
        # M3 reuses the M2 setting, so that only the extra features differ.
        "M2": {"tried": boosted, "selected": _best(boosted)},
    }


def _best(tried: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the best setting. On a tie the earlier, simpler one wins."""
    best = max(tried, key=lambda item: item["macro_f1"])
    return {key: value for key, value in best.items() if key != "macro_f1"}


def choose_champion(macro_f1: Mapping[str, float]) -> str:
    """Pick the simplest candidate within 0.01 of the best validation macro F1."""
    best = max(macro_f1[name] for name in CANDIDATES)
    for name in CANDIDATES:
        if round(best - macro_f1[name], 4) <= CHAMPION_TOLERANCE:
            return name
    raise AssertionError("the best candidate is always within the tolerance")


def review_at(truth: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """Describe what happens if rows with a lower top score go to manual review."""
    accepted = scores.max(axis=1) >= threshold
    correct = scores.argmax(axis=1) == truth
    count = int(accepted.sum())
    return {
        "threshold": threshold,
        "accepted": count,
        "review_rate": round(1 - count / len(truth), 4),
        # Undefined when nothing is accepted.
        "accepted_accuracy": round(float(correct[accepted].mean()), 4) if count else None,
    }


def choose_threshold(truth: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Accept as many rows as possible while accepted ones are at least 90% right.

    If no threshold qualifies, the selected value is None and every row needs review.
    """
    sweep = [review_at(truth, scores, threshold) for threshold in THRESHOLDS]
    qualified = [
        row
        for row in sweep
        if row["accepted"] >= MINIMUM_ACCEPTED
        and row["accepted_accuracy"] >= TARGET_ACCURACY
    ]
    best = max(qualified, key=lambda row: row["accepted"], default=None)
    return {
        "target_accuracy": TARGET_ACCURACY,
        "minimum_accepted": MINIMUM_ACCEPTED,
        "sweep": sweep,
        "selected": best["threshold"] if best else None,
    }
