"""Six hand-built numeric features, computed on the full sanitized text."""

import re
from collections.abc import Sequence

import numpy as np

# Increase when a pattern, the order or a definition changes.
FEATURES_VERSION = 1

FEATURE_NAMES = (
    "log_characters",
    "log_words",
    "sentences",
    "digit_fraction",
    "money_patterns",
    "date_patterns",
)

_SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")
_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)? dollars\b", re.I)
_DATE = re.compile(
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    # The CFPB masks day and month, which leaves only the year.
    r"|\[REDACTED\]/\d{4}\b"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}\b",
    re.I,
)


def numeric_features(sanitized: Sequence[str]) -> np.ndarray:
    """Return one row per text, with columns in the order of FEATURE_NAMES."""
    rows = [_describe(text) for text in sanitized]
    return np.array(rows, dtype=np.float32).reshape(len(rows), len(FEATURE_NAMES))


def _describe(text: str) -> tuple[float, ...]:
    words = len(text.split())
    # Text without closing punctuation still counts as one sentence.
    sentences = max(len(_SENTENCE_END.findall(text)), 1) if words else 0
    digits = sum(char.isdigit() for char in text)
    return (
        np.log1p(len(text)),
        np.log1p(words),
        sentences,
        digits / len(text) if text else 0.0,
        len(_MONEY.findall(text)),
        len(_DATE.findall(text)),
    )
