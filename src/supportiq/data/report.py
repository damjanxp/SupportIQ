"""Aggregate quality report. Contains counts only, never complaint text or IDs."""

from collections import Counter
from collections.abc import Iterable
from typing import Any

from supportiq.data.reader import REJECTION_REASONS, Complaint, Rejection


def build_quality_report(results: Iterable[Complaint | Rejection]) -> dict[str, Any]:
    """Summarize validation results. Equal inputs give equal, equally ordered output."""
    rejections: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    first_date = last_date = None

    for result in results:
        if isinstance(result, Rejection):
            rejections[result.reason] += 1
            continue
        labels[result.label] += 1
        received = result.received_at
        first_date = received if first_date is None else min(first_date, received)
        last_date = received if last_date is None else max(last_date, received)

    accepted = labels.total()
    rejected = rejections.total()
    return {
        "rows": {
            "total": accepted + rejected,
            "accepted": accepted,
            "rejected": rejected,
        },
        "rejections": {reason: rejections[reason] for reason in REJECTION_REASONS},
        "received_at": {
            "first": first_date.isoformat() if first_date else None,
            "last": last_date.isoformat() if last_date else None,
        },
        # Most frequent first, ties broken by name.
        "labels": dict(sorted(labels.items(), key=lambda item: (-item[1], item[0]))),
    }
