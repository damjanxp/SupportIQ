import hashlib
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from supportiq.ml.embeddings import EncoderError, MiniLMEncoder, embed, encode_checked
from supportiq.ml.features import FEATURE_NAMES, numeric_features


class StubEncoder:
    """Hashed bag of words. NOT a trained model: it only exercises the interface."""

    name = "stub/not-a-trained-model"
    revision = "stub-revision-1"
    dimension = 384
    max_tokens = 8

    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self.encoded += texts
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in ["bias", *text.lower().split()]:
                digest = hashlib.sha256(word.encode()).digest()
                vectors[row, int.from_bytes(digest[:4], "big") % self.dimension] += 1
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(text.split()) + 2 for text in texts]

    def later_windows(self, text: str, limit: int) -> list[str]:
        words, size = text.split(), self.max_tokens - 2
        starts = range(size, len(words), size)[:limit]
        return [" ".join(words[start : start + size]) for start in starts]


class FeatureTests(unittest.TestCase):
    def describe(self, text: str) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, numeric_features([text])[0].tolist(), strict=True))

    def test_ordinary_text(self):
        text = "I paid $1,249.50 on 12/31/2025. Then 20 dollars more on March 3! Why?"
        result = self.describe(text)
        self.assertAlmostEqual(result["log_characters"], np.log1p(len(text)), places=5)
        self.assertAlmostEqual(result["log_words"], np.log1p(13), places=5)
        self.assertEqual(result["sentences"], 3)
        self.assertAlmostEqual(result["digit_fraction"], 17 / len(text), places=5)
        self.assertEqual(result["money_patterns"], 2)
        self.assertEqual(result["date_patterns"], 2)

    def test_empty_text_is_all_zero(self):
        self.assertEqual(numeric_features([""]).tolist(), [[0.0] * 6])
        self.assertEqual(numeric_features([]).shape, (0, 6))

    def test_placeholders(self):
        result = self.describe("On [REDACTED]/2025 [REDACTED] called [PHONE]")
        self.assertEqual(result["date_patterns"], 1)
        self.assertEqual(result["money_patterns"], 0)
        self.assertEqual(result["sentences"], 1)


class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name)

    def test_cached_texts_are_not_encoded_again(self):
        encoder = StubEncoder()
        first = embed(encoder, ["a longer text", "short"], 1, self.cache)
        self.assertEqual(first.shape, (2, 384))
        self.assertEqual(first.dtype, np.float32)
        encoder.encoded.clear()
        second = embed(encoder, ["short", "new", "A  longer TEXT"], 1, self.cache)
        self.assertEqual(encoder.encoded, ["new"])
        np.testing.assert_array_equal(second[[2, 0]], first)

    def test_another_revision_does_not_reuse_vectors(self):
        embed(StubEncoder(), ["text"], 1, self.cache)
        changed = StubEncoder()
        changed.revision = "stub-revision-2"
        embed(changed, ["text"], 1, self.cache)
        self.assertEqual(changed.encoded, ["text"])

    def test_windows_are_averaged_by_token_count(self):
        encoder = StubEncoder()
        long = "a b c d e f g h i"  # Windows of 6 and 3 words: 8 and 5 tokens.
        # The stub does not cut texts, so a long first piece is encoded whole.
        parts = encoder.encode([long, "g h i"])
        expected = parts[0] * 8 + parts[1] * 5
        expected /= np.linalg.norm(expected)
        for cache in (None, self.cache):
            result = embed(encoder, [long, "a b"], 4, cache)
            np.testing.assert_allclose(result[0], expected, atol=1e-6)
            np.testing.assert_allclose(result[1], encoder.encode(["a b"])[0], atol=1e-6)

    def test_window_limit(self):
        words = " ".join("abcdefghijklmnopqrstuvwxyz")
        self.assertEqual(
            StubEncoder().later_windows(words, 2), ["g h i j k l", "m n o p q r"]
        )

    def test_bad_vectors_are_rejected(self):
        for bad in (np.zeros((1, 384)), np.full((1, 384), np.nan), np.ones((1, 3))):
            encoder = StubEncoder()
            encoder.encode = lambda texts, bad=bad: bad
            with self.subTest(shape=bad.shape), self.assertRaises(EncoderError):
                encode_checked(encoder, ["text"])

    def test_missing_encoder_fails_without_downloading(self):
        with self.assertRaisesRegex(EncoderError, "download-encoder"):
            MiniLMEncoder(self.cache / "missing")
