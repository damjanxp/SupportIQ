"""Frozen evaluation protocol: time-based partitions, label scope and sampling."""

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from supportiq.errors import SupportIQError

SEED = 42
LABEL_COUNT = 5
# Partitions with fewer rows of a class than this get a warning in the manifest.
MINIMAL_SUPPORT = 100


@dataclass(frozen=True)
class Partition:
    name: str
    first: date
    last: date  # Inclusive.
    cap: int


PARTITIONS = (
    Partition("train", date(2025, 1, 1), date(2025, 8, 31), 20_000),
    Partition("validation", date(2025, 9, 1), date(2025, 10, 31), 5_000),
    Partition("test", date(2025, 11, 1), date(2025, 12, 31), 5_000),
)


@dataclass(frozen=True, slots=True)
class Candidate:
    """An eligible complaint. Its text is stored elsewhere, at the given offset."""

    complaint_id: str
    received_at: date
    label: str
    fingerprint: str
    offset: int


class SplitError(SupportIQError):
    """The data cannot support the evaluation protocol."""


def partition_for(received_at: date) -> str | None:
    for partition in PARTITIONS:
        if partition.first <= received_at <= partition.last:
            return partition.name
    return None


def is_earlier(a: Candidate, b: Candidate) -> bool:
    """Order by date, then by ID. Length first makes numeric IDs compare as numbers."""

    def key(c: Candidate) -> tuple[date, int, str]:
        return c.received_at, len(c.complaint_id), c.complaint_id

    return key(a) < key(b)


def group_by_partition(candidates: Iterable[Candidate]) -> dict[str, list[Candidate]]:
    groups: dict[str, list[Candidate]] = {p.name: [] for p in PARTITIONS}
    for candidate in candidates:
        name = partition_for(candidate.received_at)
        if name is None:
            raise SplitError("a candidate lies outside every partition")
        groups[name].append(candidate)
    return groups


def select_labels(train: Iterable[Candidate]) -> list[str]:
    """Return the most frequent training labels, with ties broken by name."""
    counts = Counter(candidate.label for candidate in train)
    return sorted(counts, key=lambda label: (-counts[label], label))[:LABEL_COUNT]


def sample(candidates: Iterable[Candidate], cap: int) -> list[Candidate]:
    """Take a pseudo-random subset that does not depend on input order."""

    def key(candidate: Candidate) -> tuple[str, str]:
        seeded = f"{SEED}:{candidate.complaint_id}".encode()
        return hashlib.sha256(seeded).hexdigest(), candidate.complaint_id

    return sorted(candidates, key=key)[:cap]


def make_split(
    groups: Mapping[str, Sequence[Candidate]],
) -> tuple[list[str], dict[str, list[Candidate]]]:
    """Choose labels from training data only, then sample every partition."""
    labels = select_labels(groups["train"])
    split = {
        p.name: sample((c for c in groups[p.name] if c.label in labels), p.cap)
        for p in PARTITIONS
    }
    check_split(split)
    return labels, split


def check_split(split: Mapping[str, Sequence[Candidate]]) -> None:
    """Fail if a partition is empty, dates are out of order or anything overlaps."""
    ids: set[str] = set()
    fingerprints: set[str] = set()
    previous_last: date | None = None
    for partition in PARTITIONS:
        rows = split[partition.name]
        if not rows:
            raise SplitError(f"the {partition.name} partition is empty")
        dates = [row.received_at for row in rows]
        if previous_last is not None and min(dates) <= previous_last:
            raise SplitError(f"{partition.name} dates overlap an earlier partition")
        previous_last = max(dates)
        for row in rows:
            if row.complaint_id in ids or row.fingerprint in fingerprints:
                raise SplitError(f"{partition.name} repeats an ID or a text")
            ids.add(row.complaint_id)
            fingerprints.add(row.fingerprint)
