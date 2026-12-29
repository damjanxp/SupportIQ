"""Freeze all choices on validation, then evaluate the test set exactly once."""

import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from supportiq.errors import SupportIQError
from supportiq.ml.bundle import Bundle, load_bundle
from supportiq.ml.dataset import encode_labels, load_manifest, load_partition
from supportiq.ml.embeddings import Encoder
from supportiq.ml.metrics import evaluate
from supportiq.ml.selection import (
    CHAMPION_TOLERANCE,
    choose_champion,
    choose_threshold,
    review_at,
)
from supportiq.ml.templates import matches_training_template

FROZEN_NAME = "frozen.json"
FINAL_NAME = "final_test.json"


class FreezeError(SupportIQError):
    """The frozen choices are missing, changed or already used."""


@dataclass(frozen=True)
class Champion:
    bundle: Bundle
    threshold: float | None

    def needs_review(self, top_score: float) -> bool:
        return self.threshold is None or top_score < self.threshold


def load_champion(artifacts_dir: Path, reports_dir: Path) -> Champion:
    """Load the frozen champion and check that its files did not change."""
    frozen = _read_frozen(reports_dir)
    candidate = frozen["candidates"][frozen["champion"]]
    bundle = load_bundle(artifacts_dir / candidate["run_id"])
    _check_unchanged(bundle, candidate)
    return Champion(bundle, frozen["review"]["selected"])


def _read_frozen(reports_dir: Path) -> dict[str, Any]:
    path = reports_dir / FROZEN_NAME
    if not path.is_file():
        raise FreezeError(f"{path} not found; run the freeze command first")
    return json.loads(path.read_text(encoding="utf-8"))


def _check_unchanged(bundle: Bundle, candidate: dict[str, Any]) -> None:
    if bundle.metadata["model_sha256"] != candidate["model_sha256"]:
        raise FreezeError(f"{candidate['run_id']} changed after the freeze")


def freeze(
    run_ids: Sequence[str],
    data_dir: Path,
    artifacts_dir: Path,
    reports_dir: Path,
    cache_dir: Path,
    encoder: Encoder | None = None,
) -> dict[str, Any]:
    """Record candidates, champion and review threshold, using validation only."""
    if (reports_dir / FINAL_NAME).exists():
        raise FreezeError("the test set has been used, so choices can no longer change")
    fingerprint = load_manifest(data_dir)["dataset_fingerprint"]
    bundles = [load_bundle(artifacts_dir / run_id, encoder) for run_id in run_ids]
    models = {bundle.metadata["model"]: bundle for bundle in bundles}
    if set(models) != {"M0", "M1", "M2", "M3"} or len(bundles) != 4:
        raise FreezeError("exactly one run of each of M0, M1, M2 and M3 is needed")
    for bundle in bundles:
        if bundle.metadata["dataset_fingerprint"] != fingerprint:
            raise FreezeError(f"{bundle.metadata['run_id']} used another dataset")

    macro_f1 = {
        name: bundle.metadata["metrics"]["macro_f1"] for name, bundle in models.items()
    }
    champion = choose_champion(macro_f1)
    validation = load_partition(data_dir, "validation")
    champion_bundle = models[champion]
    scores = champion_bundle.predict([e.text for e in validation], cache_dir)
    truth = np.array(encode_labels(validation, champion_bundle.labels))

    frozen = {
        "dataset_fingerprint": fingerprint,
        "candidates": {
            name: {
                "run_id": bundle.metadata["run_id"],
                "model_sha256": bundle.metadata["model_sha256"],
                "validation_macro_f1": macro_f1[name],
            }
            for name, bundle in sorted(models.items())
        },
        "champion": champion,
        "champion_rule": "simplest of M1, M2, M3 within "
        f"{CHAMPION_TOLERANCE} of the best validation macro F1",
        "review": choose_threshold(truth, scores),
    }
    write_json(reports_dir / FROZEN_NAME, frozen)
    return frozen


def run_final_test(
    data_dir: Path,
    artifacts_dir: Path,
    reports_dir: Path,
    cache_dir: Path,
    encoder: Encoder | None = None,
) -> dict[str, Any]:
    """Compare all frozen candidates on the test set. A second run is refused."""
    path = reports_dir / FINAL_NAME
    if path.exists():
        raise FreezeError(f"{path} exists: the test set may be used only once")
    frozen = _read_frozen(reports_dir)
    if load_manifest(data_dir)["dataset_fingerprint"] != frozen["dataset_fingerprint"]:
        raise FreezeError("the dataset changed after the freeze")
    bundles = {}
    for name, candidate in frozen["candidates"].items():
        bundles[name] = load_bundle(artifacts_dir / candidate["run_id"], encoder)
        _check_unchanged(bundles[name], candidate)

    # Everything that can fail without the test set has been checked by now.
    test = load_partition(data_dir, "test", unseal_test=True)
    texts = [example.text for example in test]
    training = [example.text for example in load_partition(data_dir, "train")]
    is_new = ~np.array(matches_training_template(texts, training))
    champion, threshold = frozen["champion"], frozen["review"]["selected"]
    results = {}
    for name, bundle in bundles.items():
        truth = np.array(encode_labels(test, bundle.labels))
        scores = bundle.predict(texts, cache_dir)
        results[name] = {
            "run_id": bundle.metadata["run_id"],
            "metrics": evaluate(truth, scores, bundle.labels),
            "metrics_without_templates": evaluate(
                truth[is_new], scores[is_new], bundle.labels
            ),
        }
        if name == champion and threshold is not None:
            results[name]["review"] = review_at(truth, scores, threshold)
    report = {
        "evaluated_on": "test",
        "dataset_fingerprint": frozen["dataset_fingerprint"],
        "champion": champion,
        "review_threshold": threshold,
        "results": results,
    }
    write_json(path, report)
    return report


def measure_all(
    run_ids: Sequence[str], artifacts_dir: Path, data_dir: Path
) -> dict[str, Any]:
    """Measure each bundle in its own process, one after another."""
    result = {}
    for run_id in run_ids:
        command = [sys.executable, "-m", "supportiq", "latency"]
        command += ["--bundle", str(artifacts_dir / run_id), "--data", str(data_dir)]
        done = subprocess.run(command, capture_output=True, text=True, check=True)
        result[run_id] = json.loads(done.stdout)
    return result


def write_json(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
