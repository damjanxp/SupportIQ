"""Find complaints that largely reuse wording from the training set.

Many complaints follow templates shared online. Exact duplicates are already gone,
but near-duplicates can make scores look better than they are on new wording.
"""

import re
from collections.abc import Sequence

PHRASE_WORDS = 8
TEMPLATE_OVERLAP = 0.8

_PLACEHOLDER = re.compile(r"\[[A-Z]+\]")
_WORD = re.compile(r"[a-z]+")


def _phrases(text: str) -> set[str]:
    words = _WORD.findall(_PLACEHOLDER.sub(" ", text).lower())
    starts = range(max(1, len(words) - PHRASE_WORDS + 1))
    return {" ".join(words[i : i + PHRASE_WORDS]) for i in starts}


def matches_training_template(texts: Sequence[str], training: Sequence[str]) -> list[bool]:
    """Flag texts with at least 80% of their 8-word phrases present in training."""
    known: set[str] = set()
    for text in training:
        known |= _phrases(text)
    flags = []
    for text in texts:
        phrases = _phrases(text)
        flags.append(len(phrases & known) / len(phrases) >= TEMPLATE_OVERLAP)
    return flags
