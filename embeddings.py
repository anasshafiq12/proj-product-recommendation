"""
Embedding Service — wraps sentence-transformers.
Implements a lazy-loading singleton so the model is loaded once per worker.
Falls back to a deterministic random vector for test/dev environments
where the model download is undesirable.
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Sequence

import numpy as np

from app.core.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)

_model = None  # lazy singleton


def _load_model():
    """Load the SentenceTransformer model on first call."""
    global _model
    if _model is not None:
        return _model

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        logger.info("Loading embedding model '%s' on device '%s'...", settings.embedding_model, settings.embedding_device)
        t0 = time.perf_counter()
        _model = SentenceTransformer(settings.embedding_model, device=settings.embedding_device)
        logger.info("Model loaded in %.2f s", time.perf_counter() - t0)
    except ImportError:
        logger.warning(
            "sentence-transformers not installed — using deterministic stub embeddings. "
            "Install with: pip install sentence-transformers"
        )
        _model = _StubModel(dim=settings.embedding_dimension)

    return _model


class _StubModel:
    """
    Deterministic stub that produces reproducible pseudo-random unit vectors.
    Useful for local dev / CI without GPU or large model downloads.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        vectors = []
        for s in sentences:
            seed = int(hashlib.sha256(s.encode()).hexdigest(), 16) % (2**32)
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(self.dim).astype(np.float32)
            if normalize_embeddings:
                v = v / (np.linalg.norm(v) + 1e-9)
            vectors.append(v)
        return np.stack(vectors)


# ── Public API ─────────────────────────────────────────────────────────────────
def embed_texts(
    texts: Sequence[str],
    batch_size: int | None = None,
    normalize: bool = True,
) -> list[list[float]]:
    """
    Convert a list of strings into normalised embedding vectors.

    Args:
        texts:      Input strings (product descriptions, queries, …)
        batch_size: Override the default batch size from settings.
        normalize:  L2-normalise vectors (required for cosine similarity).

    Returns:
        List of float lists, shape (len(texts), embedding_dimension).
    """
    if not texts:
        return []

    model = _load_model()
    bs = batch_size or settings.embedding_batch_size

    t0 = time.perf_counter()
    embeddings: np.ndarray = model.encode(
        list(texts),
        batch_size=bs,
        show_progress_bar=False,
        normalize_embeddings=normalize,
    )
    elapsed = time.perf_counter() - t0
    logger.debug(
        "Embedded %d texts in %.3f s (%.1f texts/s)",
        len(texts), elapsed, len(texts) / max(elapsed, 1e-6),
    )

    return embeddings.tolist()


def embed_single(text: str, normalize: bool = True) -> list[float]:
    """Convenience wrapper for embedding a single string."""
    return embed_texts([text], normalize=normalize)[0]


def aggregate_vectors(
    vectors: list[list[float]],
    weights: list[float] | None = None,
) -> list[float]:
    """
    Compute a weighted mean of multiple embedding vectors and re-normalise.
    Used to build a "User Profile Vector" from past interactions.
    """
    if not vectors:
        raise ValueError("Cannot aggregate an empty list of vectors")

    arr = np.array(vectors, dtype=np.float32)  # (N, D)

    if weights:
        w = np.array(weights, dtype=np.float32).reshape(-1, 1)
        w = w / w.sum()
        mean_vec = (arr * w).sum(axis=0)
    else:
        mean_vec = arr.mean(axis=0)

    # Re-normalise
    norm = np.linalg.norm(mean_vec)
    if norm > 1e-9:
        mean_vec = mean_vec / norm

    return mean_vec.tolist()
