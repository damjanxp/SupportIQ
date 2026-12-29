"""Build the train, validation and test files and their manifest."""

import hashlib
import json
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import chain
from pathlib import Path
from typing import IO, Any

from supportiq.data.reader import REJECTION_REASONS, Rejection, read_complaints
from supportiq.data.sanitize import SANITIZER_VERSION, fingerprint, has_content, sanitize
from supportiq.data.split import (
    MINIMAL_SUPPORT,
    PARTITIONS,
    SEED,
    Candidate,
    group_by_partition,
    is_earlier,
    make_split,
    partition_for,
)

MANIFEST_NAME = "manifest.json"


def prepare(
    source_paths: Sequence[Path],
    output_dir: Path,
    *,
    source: str,
    retrieved_on: str,
    member: str | None = None,
) -> dict[str, Any]:
    """Create one JSONL file per partition and return the aggregate manifest.

    If an ID occurs in several files, the first file given takes precedence.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_NAME
    # The manifest is written last, so its presence marks a complete dataset.
    manifest_path.unlink(missing_ok=True)

    # Sanitized texts wait on disk because a full export does not fit in memory.
    with tempfile.TemporaryFile(dir=output_dir) as spool:
        candidates, funnel, conflicts = _collect(source_paths, member, spool)
        groups = group_by_partition(candidates)
        labels, split = make_split(groups)
        for name, rows in split.items():
            _write_partition(output_dir / f"{name}.jsonl", rows, spool)

    manifest = {
        "source": {
            "description": source,
            "retrieved_on": retrieved_on,
            "files": [_describe_file(path) for path in source_paths],
        },
        "seed": SEED,
        "sanitizer_version": SANITIZER_VERSION,
        "dataset_fingerprint": _dataset_fingerprint(split),
        "funnel": funnel,
        "texts_with_conflicting_labels": conflicts,
        "labels": labels,
        "partitions": {
            p.name: _describe(p.name, groups[p.name], split[p.name], labels)
            for p in PARTITIONS
        },
    }
    manifest["warnings"] = _warnings(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _collect(
    paths: Sequence[Path], member: str | None, spool: IO[bytes]
) -> tuple[list[Candidate], dict[str, Any], int]:
    """Read, sanitize and deduplicate. Return candidates, row counts and conflicts."""
    rejections: Counter[str] = Counter()
    total = outside = without_content = duplicates = 0
    kept: dict[str, Candidate] = {}
    conflicting: set[str] = set()

    accepted_ids: set[str] = set()
    results = chain.from_iterable(
        read_complaints(path, member, accepted_ids) for path in paths
    )

    for result in results:
        total += 1
        if isinstance(result, Rejection):
            rejections[result.reason] += 1
            continue
        if partition_for(result.received_at) is None:
            outside += 1
            continue
        text = sanitize(result.text)
        if not has_content(text):
            without_content += 1
            continue

        key = fingerprint(text)
        candidate = Candidate(
            result.complaint_id, result.received_at, result.label, key, spool.tell()
        )
        existing = kept.get(key)
        if existing is not None:
            duplicates += 1
            if existing.label != candidate.label:
                conflicting.add(key)
            if not is_earlier(candidate, existing):
                continue
        kept[key] = candidate
        spool.write(json.dumps(text).encode("ascii") + b"\n")

    funnel = {
        "rows_read": total,
        "rejected": {reason: rejections[reason] for reason in REJECTION_REASONS},
        "outside_date_window": outside,
        "no_content_after_redaction": without_content,
        "duplicate_text": duplicates,
        "eligible": len(kept),
    }
    return list(kept.values()), funnel, len(conflicting)


def _write_partition(path: Path, rows: Sequence[Candidate], spool: IO[bytes]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            spool.seek(row.offset)
            record = {
                "complaint_id": row.complaint_id,
                "received_at": row.received_at.isoformat(),
                "text": json.loads(spool.readline()),
                "label": row.label,
                "fingerprint": row.fingerprint,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _describe_file(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"name": path.name, "size_bytes": path.stat().st_size, "sha256": checksum}


def _dataset_fingerprint(split: Mapping[str, Sequence[Candidate]]) -> str:
    """Hash the exact membership, labels and texts of all partitions."""
    digest = hashlib.sha256()
    for name, rows in split.items():
        for row in rows:
            fields = [name, row.complaint_id, row.label, row.fingerprint]
            digest.update(json.dumps(fields).encode("ascii") + b"\n")
    return digest.hexdigest()


def _describe(
    name: str,
    eligible: Sequence[Candidate],
    selected: Sequence[Candidate],
    labels: Sequence[str],
) -> dict[str, Any]:
    partition = next(p for p in PARTITIONS if p.name == name)
    all_counts = Counter(row.label for row in eligible)
    selected_counts = Counter(row.label for row in selected)
    in_scope = sum(all_counts[label] for label in labels)
    unsupported = sorted(
        (label for label in all_counts if label not in labels),
        key=lambda label: (-all_counts[label], label),
    )
    return {
        "first_date": partition.first.isoformat(),
        "last_date": partition.last.isoformat(),
        "cap": partition.cap,
        "eligible": len(eligible),
        "in_scope": in_scope,
        "coverage": round(in_scope / len(eligible), 4),
        "selected": len(selected),
        "selected_by_label": {label: selected_counts[label] for label in labels},
        "unsupported_labels": {label: all_counts[label] for label in unsupported},
    }


def _warnings(manifest: Mapping[str, Any]) -> list[str]:
    warnings = []
    for name, info in manifest["partitions"].items():
        if info["selected"] < info["cap"]:
            warnings.append(f"{name}: {info['selected']} rows, below the {info['cap']} cap")
        for label, count in info["selected_by_label"].items():
            if count < MINIMAL_SUPPORT:
                warnings.append(f"{name}: only {count} rows for {label!r}")
    return warnings
