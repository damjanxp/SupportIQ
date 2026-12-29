"""Versioned model bundles: a fitted model plus everything needed to trust it.

Models are stored with joblib, which can run code while loading. Load only bundles
created on this machine.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import sklearn

from supportiq.data.sanitize import SANITIZER_VERSION, sanitize
from supportiq.errors import SupportIQError
from supportiq.ml.embeddings import (
    Encoder,
    MiniLMEncoder,
    describe_encoder,
    embed,
)
from supportiq.ml.features import FEATURE_NAMES, FEATURES_VERSION, numeric_features

BUNDLE_VERSION = 1
MODEL_NAME = "model.joblib"
METADATA_NAME = "bundle.json"

# What the model receives: text, embedding, or embedding plus numeric features.
InputKind = Literal["text", "embedding", "embedding+numeric"]


class BundleError(SupportIQError):
    """The bundle is damaged or incompatible with this code."""


@dataclass(frozen=True)
class Bundle:
    model: Any
    metadata: dict[str, Any]
    encoder: Encoder | None = None

    @property
    def labels(self) -> list[str]:
        return self.metadata["labels"]

    @property
    def windows(self) -> int:
        return self.metadata.get("windows", 1)

    def predict(self, texts: Sequence[str], cache_dir: Path | None = None) -> np.ndarray:
        """Return one row of scores per raw text, in the frozen label order.

        The cache is for repeated evaluation of prepared data, not for live requests.
        """
        sanitized = [sanitize(text) for text in texts]
        inputs: Any = sanitized
        if self.encoder is not None:
            vectors = embed(self.encoder, sanitized, self.windows, cache_dir)
            inputs = model_inputs(self.metadata["input"], vectors, sanitized)
        return predict_scores(self.model, inputs, len(self.labels))


def model_inputs(
    kind: InputKind, vectors: np.ndarray, sanitized: Sequence[str]
) -> np.ndarray:
    """Build the dense input. Training and inference both use this function."""
    if kind == "embedding":
        return vectors
    if kind == "embedding+numeric":
        return np.hstack([vectors, numeric_features(sanitized)])
    raise BundleError(f"{kind!r} is not a dense input")


def predict_scores(model: Any, inputs: Any, label_count: int) -> np.ndarray:
    """Predict and check that scores are aligned, finite and sum to one."""
    if list(model.classes_) != list(range(label_count)):
        raise BundleError("model classes do not match the label order")
    scores = np.asarray(model.predict_proba(inputs))
    if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
        raise BundleError("model scores are not valid probabilities")
    return scores


def save_bundle(directory: Path, model: Any, metadata: dict[str, Any]) -> None:
    """Write a new bundle. Existing bundles are never overwritten."""
    directory.mkdir(parents=True, exist_ok=False)
    model_path = directory / MODEL_NAME
    joblib.dump(model, model_path, compress=3)
    complete = {
        "bundle_version": BUNDLE_VERSION,
        "sanitizer_version": SANITIZER_VERSION,
        "sklearn_version": sklearn.__version__,
        "model_sha256": _sha256(model_path),
        **metadata,
    }
    (directory / METADATA_NAME).write_text(
        json.dumps(complete, indent=2) + "\n", encoding="utf-8"
    )


def load_bundle(directory: Path, encoder: Encoder | None = None) -> Bundle:
    """Load and verify a bundle. The encoder is loaded from disk if none is given."""
    try:
        metadata = json.loads((directory / METADATA_NAME).read_text(encoding="utf-8"))
        checksum = _sha256(directory / MODEL_NAME)
    except (OSError, json.JSONDecodeError) as error:
        raise BundleError(f"cannot read the bundle in {directory}") from error
    expected = {
        "bundle_version": BUNDLE_VERSION,
        "sanitizer_version": SANITIZER_VERSION,
        "sklearn_version": sklearn.__version__,
        "model_sha256": checksum,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise BundleError(f"{key} is {metadata.get(key)}, expected {value}")
    if "encoder" not in metadata:
        encoder = None  # The model reads text directly.
    else:
        encoder = encoder or MiniLMEncoder()
        _check_semantic(metadata, encoder)
    return Bundle(joblib.load(directory / MODEL_NAME), metadata, encoder)


def _check_semantic(metadata: dict[str, Any], encoder: Encoder) -> None:
    import xgboost

    expected = {
        "encoder": describe_encoder(encoder),
        "xgboost_version": xgboost.__version__,
    }
    if metadata["input"] == "embedding+numeric":
        expected["features_version"] = FEATURES_VERSION
        expected["feature_names"] = list(FEATURE_NAMES)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise BundleError(f"{key} is {metadata.get(key)}, expected {value}")


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
