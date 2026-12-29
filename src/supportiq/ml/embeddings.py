"""Frozen sentence encoder and an on-disk cache of its vectors."""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from supportiq.data.sanitize import SANITIZER_VERSION, fingerprint
from supportiq.errors import SupportIQError

MINILM_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# Only what the PyTorch encoder needs. The repository also holds other formats.
MINILM_FILES = ("*.json", "vocab.txt", "model.safetensors", "1_Pooling/config.json")
MINILM_DIR = Path("artifacts/encoders/all-MiniLM-L6-v2")

BATCH_SIZE = 16
SAVE_EVERY = 4000


class EncoderError(SupportIQError):
    """The encoder is missing or returns unusable vectors."""


class Encoder(Protocol):
    name: str
    revision: str
    dimension: int
    max_tokens: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...

    def count_tokens(self, texts: Sequence[str]) -> list[int]: ...

    def later_windows(self, text: str, limit: int) -> list[str]: ...


class MiniLMEncoder:
    """all-MiniLM-L6-v2 with fixed weights, loaded from local files only."""

    name = MINILM_NAME
    revision = MINILM_REVISION
    dimension = 384

    def __init__(self, directory: Path = MINILM_DIR) -> None:
        if not (directory / "model.safetensors").is_file():
            raise EncoderError(f"no encoder in {directory}; run download-encoder first")
        from sentence_transformers import SentenceTransformer

        self._model: Any = SentenceTransformer(str(directory), local_files_only=True)
        self.max_tokens = int(self._model.max_seq_length)
        self.device = str(self._model.device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._model.encode(
            list(texts),
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Count tokens before truncation, including the two special tokens."""
        encoded = self._model.tokenizer(list(texts), truncation=False, verbose=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def later_windows(self, text: str, limit: int) -> list[str]:
        """Return up to `limit` pieces of text beyond the first encoder window."""
        offsets = self._model.tokenizer(
            text,
            truncation=False,
            verbose=False,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )["offset_mapping"]
        size = self.max_tokens - 2  # Two special tokens are added to every window.
        starts = range(size, len(offsets), size)[:limit]
        return [
            text[offsets[start][0] : offsets[min(start + size, len(offsets)) - 1][1]]
            for start in starts
        ]


def download_minilm(directory: Path = MINILM_DIR) -> Path:
    """Fetch the pinned revision. This is the only function that uses the network."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        MINILM_NAME,
        revision=MINILM_REVISION,
        local_dir=directory,
        allow_patterns=list(MINILM_FILES),
    )
    return directory


def describe_encoder(encoder: Encoder) -> dict[str, Any]:
    return {
        "name": encoder.name,
        "revision": encoder.revision,
        "dimension": encoder.dimension,
        "max_tokens": encoder.max_tokens,
    }


def encode_checked(encoder: Encoder, sanitized: Sequence[str]) -> np.ndarray:
    """Encode and verify the shape, finiteness and unit length of the vectors."""
    vectors = np.asarray(encoder.encode(sanitized), dtype=np.float32)
    if vectors.shape != (len(sanitized), encoder.dimension):
        raise EncoderError(f"unexpected embedding shape {vectors.shape}")
    # A non-finite value also fails this comparison.
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3):
        raise EncoderError("embeddings are not normalized")
    return vectors


def embed(
    encoder: Encoder, sanitized: Sequence[str], windows: int, cache_dir: Path | None
) -> np.ndarray:
    """Return one vector per text.

    With one window the encoder cuts off long texts. With more, the vectors of the
    first `windows` pieces are averaged by token count and normalized again.
    """
    if windows == 1:
        return _embed_first_window(encoder, sanitized, cache_dir)
    # The first piece is the text itself, because the encoder cuts it anyway. Its
    # vector is therefore shared with the single-window cache.
    pieces = [[text, *encoder.later_windows(text, windows - 1)] for text in sanitized]
    flat = [piece for group in pieces for piece in group]
    vectors = _embed_first_window(encoder, flat, cache_dir)
    tokens = np.minimum(encoder.count_tokens(flat), encoder.max_tokens)
    owner = np.repeat(np.arange(len(pieces)), [len(group) for group in pieces])
    pooled = np.zeros((len(pieces), encoder.dimension), dtype=np.float32)
    np.add.at(pooled, owner, vectors * tokens[:, None].astype(np.float32))
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


def _embed_first_window(
    encoder: Encoder, sanitized: Sequence[str], cache_dir: Path | None
) -> np.ndarray:
    """Encode texts, computing only those missing from the cache.

    The key ignores case and whitespace, as does the uncased MiniLM tokenizer.
    """
    if cache_dir is None:
        return encode_checked(encoder, sanitized)
    parts = [encoder.name.split("/")[-1], encoder.revision]
    parts += [f"tokens{encoder.max_tokens}", f"sanitizer{SANITIZER_VERSION}"]
    path = cache_dir / ("-".join(parts) + ".npz")
    keys = [fingerprint(text) for text in sanitized]
    known = _read_cache(path)
    missing = {k: t for k, t in zip(keys, sanitized, strict=True) if k not in known}

    # Similar lengths share a batch, which avoids wasted padding.
    pending = sorted(missing.items(), key=lambda item: len(item[1]))
    for start in range(0, len(pending), SAVE_EVERY):
        chunk = pending[start : start + SAVE_EVERY]
        vectors = encode_checked(encoder, [text for _, text in chunk])
        known.update(zip((key for key, _ in chunk), vectors, strict=True))
        _write_cache(path, known)
    return np.stack([known[key] for key in keys])


def _read_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return dict(zip(data["keys"].tolist(), data["vectors"], strict=True))


def _write_cache(path: Path, known: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, keys=np.array(list(known)), vectors=np.stack(list(known.values())))
    os.replace(temporary, path)  # An interrupted run cannot damage the cache.
