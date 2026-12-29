"""Redaction of personal details and text fingerprints.

The CFPB removes most personal details before publication. These rules catch
common leftovers. They do not detect names or postal addresses.
"""

import hashlib
import re
import unicodedata

# Increase when a rule changes: fingerprints and cached embeddings depend on it.
SANITIZER_VERSION = 2

# The CFPB writes amounts as {$249.00}, {$.99} or {$XXXX}, sometimes without the
# closing brace. Restore ordinary notation.
_AMOUNT = re.compile(r"\{\$([^{}\s]*)\}?")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\"]*[^\s<>\".,;:!?)]", re.I)
# CFPB masks: XXXX, XXXX XXXX, XX/XX/XXXX. Long masks and dates are often glued to a
# neighboring word. Shorter runs must stand alone, so that Exxon or XXL survive.
_MASK = re.compile(
    r"X(?:X/XX(?!X)|X{3,}|(?<!\wX)X{1,2}(?!\w))(?:[ /-]+(?:X{4,}|X{2,3}(?!\w)))*"
)

# (required fragment, full pattern, placeholder), applied in order.
# The fragment is a fast test that must match somewhere before the slower full
# pattern can. The lookbehinds keep money such as $12345678 intact.
_NUMBER_RULES = (
    (
        re.compile(r"\d\d-\d{4}"),
        re.compile(r"(?<![\w$-])\d{3}-\d{2}-\d{4}(?![\w-])"),
        "[ID]",
    ),
    (
        re.compile(r"\d{4}[ -]\d{4}"),
        re.compile(r"(?<![\w$-])\d{4}(?:[ -]\d{4}){2,3}(?![\w-])"),
        "[ID]",
    ),
    (
        re.compile(r"\d{3}[ .-]\d{4}"),
        re.compile(
            r"(?<![\w$-])(?:\+?1[ .-]?)?(?:\(\d{3}\) ?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-])"
        ),
        "[PHONE]",
    ),
    (
        re.compile(r"\d{8}"),
        re.compile(r"(?<![\w$])(?<!\d[.,])[A-Za-z]{0,4}\d{8,}(?!\w)"),
        "[ID]",
    ),
)

_PLACEHOLDER = re.compile(r"\[(?:EMAIL|URL|ID|PHONE|REDACTED)\]")


def sanitize(text: str) -> str:
    """Replace contact details, long identifiers and CFPB masks with placeholders."""
    # The cheap checks skip rules that cannot match, which matters on large exports.
    if "{$" in text:
        text = _AMOUNT.sub(r"$\1", text)
    if "@" in text:
        text = _EMAIL.sub("[EMAIL]", text)
    lowered = text.lower()
    if "://" in lowered or "www." in lowered:
        text = _URL.sub("[URL]", text)
    for fragment, pattern, replacement in _NUMBER_RULES:
        if fragment.search(text):
            text = pattern.sub(replacement, text)
    if "XX" in text:
        text = _MASK.sub("[REDACTED]", text)
    return text


def has_content(sanitized: str) -> bool:
    """Return whether any letter remains once placeholders are removed."""
    return any(char.isalpha() for char in _PLACEHOLDER.sub("", sanitized))


def fingerprint(sanitized: str) -> str:
    """Hash text while ignoring case, Unicode form and repeated whitespace."""
    normalized = unicodedata.normalize("NFKC", sanitized).casefold()
    return hashlib.sha256(" ".join(normalized.split()).encode("utf-8")).hexdigest()
