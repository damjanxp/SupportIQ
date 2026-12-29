"""Load prepared partitions and verify them against the manifest."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from supportiq.data.prepare import MANIFEST_NAME
from supportiq.data.sanitize import SANITIZER_VERSION, fingerprint
from supportiq.errors import SupportIQError


class DatasetError(SupportIQError):
    """The prepared data is missing, inconsistent or must not be read yet."""


@dataclass(frozen=True)
class Example:
    complaint_id: str
    received_at: str
    label: str
    text: str = field(repr=False)


def load_manifest(data_dir: Path) -> dict[str, Any]:
    path = data_dir / MANIFEST_NAME
    if not path.is_file():
        raise DatasetError(f"{path} not found; run the prepare command first")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["sanitizer_version"] != SANITIZER_VERSION:
        raise DatasetError("the data was made by another sanitizer; run prepare again")
    return manifest


def load_partition(
    data_dir: Path, name: str, *, unseal_test: bool = False
) -> list[Example]:
    """Read one partition. The test set needs an explicit flag to prevent accidents."""
    if name == "test" and not unseal_test:
        raise DatasetError("the test set stays sealed until the final evaluation")
    manifest = load_manifest(data_dir)
    examples = []
    with (data_dir / f"{name}.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if fingerprint(row["text"]) != row["fingerprint"]:
                raise DatasetError(f"{name} contains a modified text")
            examples.append(
                Example(row["complaint_id"], row["received_at"], row["label"], row["text"])
            )
    if len(examples) != manifest["partitions"][name]["selected"]:
        raise DatasetError(f"{name} does not have the row count in the manifest")
    return examples


def encode_labels(examples: Sequence[Example], labels: Sequence[str]) -> list[int]:
    """Map labels to their position in the frozen label order."""
    index = {label: i for i, label in enumerate(labels)}
    return [index[example.label] for example in examples]
