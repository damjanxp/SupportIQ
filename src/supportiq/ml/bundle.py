"""Versioned model bundles: a fitted model plus everything needed to trust it.

Models are stored with joblib, which can run code while loading. Load only bundles
created on this machine.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn

from supportiq.data.sanitize import SANITIZER_VERSION, sanitize
from supportiq.errors import SupportIQError

BUNDLE_VERSION = 1
MODEL_NAME = "model.joblib"
METADATA_NAME = "bundle.json"


class BundleError(SupportIQError):
    """The bundle is damaged or incompatible with this code."""


@dataclass(frozen=True)
class Bundle:
    model: Any
    metadata: dict[str, Any]

    @property
    def labels(self) -> list[str]:
        return self.metadata["labels"]

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Return one row of scores per raw text, in the frozen label order."""
        return predict_scores(self.model, [sanitize(t) for t in texts], len(self.labels))


def predict_scores(model: Any, sanitized: Sequence[str], label_count: int) -> np.ndarray:
    """Predict and check that scores are aligned, finite and sum to one."""
    if list(model.classes_) != list(range(label_count)):
        raise BundleError("model classes do not match the label order")
    scores = np.asarray(model.predict_proba(sanitized))
    if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1, atol=1e-6):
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


def load_bundle(directory: Path) -> Bundle:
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
    return Bundle(joblib.load(directory / MODEL_NAME), metadata)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
