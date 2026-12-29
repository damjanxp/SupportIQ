"""Train the candidate models and evaluate them on the validation set."""

import json
import platform
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.utils.class_weight import compute_sample_weight

from supportiq.data.split import SEED
from supportiq.ml.bundle import (
    InputKind,
    load_bundle,
    model_inputs,
    predict_scores,
    save_bundle,
)
from supportiq.ml.dataset import encode_labels, load_manifest, load_partition
from supportiq.ml.embeddings import Encoder, describe_encoder, embed
from supportiq.ml.features import FEATURE_NAMES, FEATURES_VERSION
from supportiq.ml.metrics import evaluate
from supportiq.ml.templates import matches_training_template

TFIDF = {"ngram_range": (1, 2), "min_df": 3, "max_features": 40_000, "sublinear_tf": True}
LOGISTIC = {"C": 1.0, "class_weight": None, "max_iter": 1000}
XGBOOST = {
    "objective": "multi:softprob",
    "tree_method": "hist",
    "max_depth": 5,
    "learning_rate": 0.08,
    "n_estimators": 200,
    "subsample": 0.85,
    "colsample_bytree": 0.8,
    "n_jobs": 4,
}
# Choices around XGBoost itself: encoder windows per text and class weighting.
SEMANTIC = {"n_estimators": 200, "class_weight": None, "windows": 1}

# Synthetic complaints used to check that a reloaded bundle gives the same scores.
SAMPLE_REQUESTS = (
    "My credit card statement shows the same $249 charge twice on December 12.",
    "A collector keeps calling about a debt that I do not owe.",
    "The bank closed my checking account and kept the remaining balance.",
    "My credit report lists an account that was opened by an identity thief.",
    "I sent money through the app and the recipient never received it.",
)


def build_models(
    logistic: Mapping[str, Any],
) -> dict[str, tuple[Any, dict[str, Any]]]:
    """Return each unfitted model with the configuration to record."""
    logistic = {**LOGISTIC, **logistic}
    return {
        "M0": (
            DummyClassifier(strategy="most_frequent"),
            {"classifier": "DummyClassifier", "strategy": "most_frequent"},
        ),
        "M1": (
            make_pipeline(TfidfVectorizer(**TFIDF), LogisticRegression(**logistic)),
            {"vectorizer": "TfidfVectorizer", **TFIDF}
            | {"classifier": "LogisticRegression", **logistic},
        ),
    }


@dataclass(frozen=True)
class TrainingData:
    manifest: dict[str, Any]
    train_texts: list[str]
    train_y: np.ndarray
    validation_texts: list[str]
    validation_y: np.ndarray
    # Validation rows that do not mostly repeat training wording.
    is_new: np.ndarray

    @property
    def labels(self) -> list[str]:
        return self.manifest["labels"]


def load_training_data(data_dir: Path) -> TrainingData:
    manifest = load_manifest(data_dir)
    train = load_partition(data_dir, "train")
    validation = load_partition(data_dir, "validation")
    train_texts = [example.text for example in train]
    validation_texts = [example.text for example in validation]
    return TrainingData(
        manifest=manifest,
        train_texts=train_texts,
        train_y=np.array(encode_labels(train, manifest["labels"])),
        validation_texts=validation_texts,
        validation_y=np.array(encode_labels(validation, manifest["labels"])),
        is_new=~np.array(matches_training_template(validation_texts, train_texts)),
    )


def train_baselines(
    data_dir: Path,
    artifacts_dir: Path,
    reports_dir: Path,
    logistic: Mapping[str, Any] = LOGISTIC,
) -> list[dict[str, Any]]:
    """Fit M0 and M1 on training data. Save a bundle and an aggregate report for each."""
    data = load_training_data(data_dir)
    started = _timestamp()
    reports = []
    for name, (model, config) in build_models(logistic).items():
        fit_seconds = _fit(model, data.train_texts, data.train_y)
        scores, predict_seconds = _score(model, data.validation_texts, data)
        report = _report(f"{name}-{started}", name, config, data, scores) | {
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
        }
        if isinstance(model, Pipeline):
            report |= _describe_linear(model, data.labels)
        directory = artifacts_dir / report["run_id"]
        save_bundle(directory, model, _metadata(report, data, "text"))
        _check_reload(directory, model, SAMPLE_REQUESTS, data)
        _write_json(reports_dir / f"{report['run_id']}.json", report)
        reports.append(report)
    return reports


def train_semantic(
    data_dir: Path,
    artifacts_dir: Path,
    reports_dir: Path,
    cache_dir: Path,
    encoder: Encoder,
    setting: Mapping[str, Any] = SEMANTIC,
) -> list[dict[str, Any]]:
    """Fit XGBoost on frozen embeddings (M2) and with numeric features added (M3)."""
    import xgboost

    data = load_training_data(data_dir)
    clock = time.perf_counter()
    windows = setting["windows"]
    train_vectors = embed(encoder, data.train_texts, windows, cache_dir)
    validation_vectors = embed(encoder, data.validation_texts, windows, cache_dir)
    embedding_seconds = round(time.perf_counter() - clock, 1)
    shared = {
        "encoder": describe_encoder(encoder),
        "windows": windows,
        "embedding_seconds_including_cache": embedding_seconds,
        "truncated_share": {
            "train": _truncated_share(encoder, data.train_texts),
            "validation": _truncated_share(encoder, data.validation_texts),
        },
    }
    sample_vectors = embed(encoder, SAMPLE_REQUESTS, windows, None)
    parameters = {**XGBOOST, "n_estimators": setting["n_estimators"]}
    weights = compute_sample_weight(setting["class_weight"], data.train_y)

    started = _timestamp()
    kinds: dict[str, InputKind] = {"M2": "embedding", "M3": "embedding+numeric"}
    reports = []
    for name, kind in kinds.items():
        model = xgboost.XGBClassifier(**parameters, random_state=SEED)
        train_x = model_inputs(kind, train_vectors, data.train_texts)
        clock = time.perf_counter()
        validation_x = model_inputs(kind, validation_vectors, data.validation_texts)
        input_seconds = round(time.perf_counter() - clock, 3)

        fit_seconds = _fit(model, train_x, data.train_y, sample_weight=weights)
        scores, predict_seconds = _score(model, validation_x, data)
        config = {"classifier": "XGBClassifier", **parameters}
        config["class_weight"] = setting["class_weight"]
        report = _report(f"{name}-{started}", name, config, data, scores) | {
            "input_columns": train_x.shape[1],
            "fit_seconds": fit_seconds,
            # Encoding is excluded: it is the same for both models.
            "input_seconds": input_seconds,
            "predict_seconds": predict_seconds,
            **shared,
        }
        report["environment"]["xgboost"] = xgboost.__version__
        metadata = _metadata(report, data, kind) | {"xgboost_version": xgboost.__version__}
        if kind == "embedding+numeric":
            metadata["features_version"] = FEATURES_VERSION
            metadata["feature_names"] = list(FEATURE_NAMES)
        directory = artifacts_dir / report["run_id"]
        save_bundle(directory, model, metadata)
        inputs = model_inputs(kind, sample_vectors, SAMPLE_REQUESTS)
        _check_reload(directory, model, inputs, data, encoder)
        _write_json(reports_dir / f"{report['run_id']}.json", report)
        reports.append(report)
    return reports


def _fit(model: Any, inputs: Any, y: np.ndarray, **options: Any) -> float:
    clock = time.perf_counter()
    model.fit(inputs, y, **options)
    return round(time.perf_counter() - clock, 1)


def _score(model: Any, inputs: Any, data: TrainingData) -> tuple[np.ndarray, float]:
    clock = time.perf_counter()
    scores = predict_scores(model, inputs, len(data.labels))
    return scores, round(time.perf_counter() - clock, 3)


def _report(
    run_id: str, name: str, config: dict[str, Any], data: TrainingData, scores: np.ndarray
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model": name,
        "config": config,
        "seed": SEED,
        "git_revision": _git_revision(),
        "environment": _environment(),
        "dataset_fingerprint": data.manifest["dataset_fingerprint"],
        "train_rows": len(data.train_texts),
        "evaluated_on": "validation",
        "metrics": evaluate(data.validation_y, scores, data.labels),
        # The same model, scored without rows that mostly repeat training wording.
        "metrics_without_templates": evaluate(
            data.validation_y[data.is_new], scores[data.is_new], data.labels
        ),
    }


def _metadata(
    report: dict[str, Any], data: TrainingData, kind: InputKind
) -> dict[str, Any]:
    return {
        "labels": data.labels,
        "input": kind,
        "review_threshold": None,  # Chosen on validation in a later phase.
        **report,
    }


def _truncated_share(encoder: Encoder, texts: Sequence[str]) -> float:
    counts = np.array(encoder.count_tokens(texts))
    return round(float((counts > encoder.max_tokens).mean()), 4)


def _timestamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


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


def _check_reload(
    directory: Path,
    model: Any,
    inputs: Any,
    data: TrainingData,
    encoder: Encoder | None = None,
) -> None:
    """Compare the fitted model with its saved copy, which starts from raw text."""
    expected = predict_scores(model, inputs, len(data.labels))
    actual = load_bundle(directory, encoder).predict(SAMPLE_REQUESTS)
    if not np.allclose(expected, actual, atol=1e-6):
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
