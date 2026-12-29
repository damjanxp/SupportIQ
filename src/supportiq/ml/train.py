"""Train the baseline models and evaluate them on the validation set."""

import json
import platform
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from supportiq.data.split import SEED
from supportiq.ml.bundle import load_bundle, predict_scores, save_bundle
from supportiq.ml.dataset import encode_labels, load_manifest, load_partition
from supportiq.ml.metrics import evaluate
from supportiq.ml.templates import matches_training_template

TFIDF = {"ngram_range": (1, 2), "min_df": 3, "max_features": 40_000, "sublinear_tf": True}
LOGISTIC = {"C": 1.0, "max_iter": 1000}

# Synthetic complaints used to check that a reloaded bundle gives the same scores.
SAMPLE_REQUESTS = (
    "My credit card statement shows the same $249 charge twice on December 12.",
    "A collector keeps calling about a debt that I do not owe.",
    "The bank closed my checking account and kept the remaining balance.",
    "My credit report lists an account that was opened by an identity thief.",
    "I sent money through the app and the recipient never received it.",
)


def build_models() -> dict[str, tuple[Any, dict[str, Any]]]:
    """Return each unfitted model with the configuration to record."""
    return {
        "M0": (
            DummyClassifier(strategy="most_frequent"),
            {"classifier": "DummyClassifier", "strategy": "most_frequent"},
        ),
        "M1": (
            make_pipeline(TfidfVectorizer(**TFIDF), LogisticRegression(**LOGISTIC)),
            {"vectorizer": "TfidfVectorizer", **TFIDF}
            | {"classifier": "LogisticRegression", **LOGISTIC},
        ),
    }


def train_baselines(
    data_dir: Path, artifacts_dir: Path, reports_dir: Path
) -> list[dict[str, Any]]:
    """Fit on training data only. Save one bundle and one aggregate report per model."""
    manifest = load_manifest(data_dir)
    labels = manifest["labels"]
    train = load_partition(data_dir, "train")
    validation = load_partition(data_dir, "validation")
    train_texts = [example.text for example in train]
    validation_texts = [example.text for example in validation]
    train_y = encode_labels(train, labels)
    validation_y = np.array(encode_labels(validation, labels))
    is_new = ~np.array(matches_training_template(validation_texts, train_texts))

    started = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    reports = []
    for name, (model, config) in build_models().items():
        clock = time.perf_counter()
        model.fit(train_texts, train_y)
        fit_seconds = time.perf_counter() - clock
        scores = predict_scores(model, validation_texts, len(labels))

        report = {
            "run_id": f"{name}-{started}",
            "model": name,
            "config": config,
            "seed": SEED,
            "git_revision": _git_revision(),
            "environment": _environment(),
            "dataset_fingerprint": manifest["dataset_fingerprint"],
            "train_rows": len(train),
            "fit_seconds": round(fit_seconds, 1),
            "evaluated_on": "validation",
            "metrics": evaluate(validation_y, scores, labels),
            # The same model, scored without rows that mostly repeat training wording.
            "metrics_without_templates": evaluate(
                validation_y[is_new], scores[is_new], labels
            ),
        }
        if isinstance(model, Pipeline):
            report |= _describe_linear(model, labels)

        bundle_dir = artifacts_dir / report["run_id"]
        metadata = {
            "labels": labels,
            "input": "sanitized narrative text",
            "review_threshold": None,  # Chosen on validation in a later phase.
            **report,
        }
        save_bundle(bundle_dir, model, metadata)
        _check_reload(bundle_dir, model, len(labels))
        _write_json(reports_dir / f"{report['run_id']}.json", report)
        reports.append(report)
    return reports


def _describe_linear(model: Pipeline, labels: Sequence[str]) -> dict[str, Any]:
    vectorizer, classifier = model[0], model[-1]
    names = vectorizer.get_feature_names_out()
    return {
        "feature_count": len(names),
        "converged": bool(classifier.n_iter_.max() < classifier.max_iter),
        # Terms that push the score of a label up the most.
        "top_terms": {
            label: names[np.argsort(-classifier.coef_[i])[:12]].tolist()
            for i, label in enumerate(labels)
        },
    }


def _check_reload(directory: Path, model: Any, label_count: int) -> None:
    expected = predict_scores(model, SAMPLE_REQUESTS, label_count)
    actual = load_bundle(directory).predict(SAMPLE_REQUESTS)
    if not np.array_equal(expected, actual):
        raise RuntimeError(f"the reloaded bundle in {directory} gives other scores")


def _git_revision() -> str | None:
    """Return the current commit, marked if there are uncommitted changes."""
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=12", "--exclude=*"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "platform": platform.system(),
    }


def _write_json(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
