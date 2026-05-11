"""
Embedder module.

Wraps a sentence-transformer model and exposes a clean, batched encoding API.
We isolate the model behind an interface so the rest of the system never
imports sentence-transformers directly — this makes it trivial to swap in
OpenAI embeddings, Cohere, or a self-hosted model later.

If sentence-transformers can't load the model (air-gapped env, no network,
unit tests), we transparently fall back to a deterministic hashing-based
embedder. Same shape, same interface — search will still work, just with
lower semantic quality. This is a real pattern: useful for CI, for offline
deploys, and as a sanity check while the model warms up.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


class _HashingEmbedder:
    """
    Fallback: deterministic, dependency-free, no network.

    Each token is hashed into D buckets with a +1/-1 sign (the signed-hashing
    trick from Weinberger et al. 2009). We then L2-normalize so dot product
    equals cosine similarity. Quality is much lower than a real transformer,
    but token-overlap queries still retrieve sensible matches — enough to
    verify the rest of the pipeline works.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _embed_one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in self._tokenize(text):
            h = hashlib.md5(tok.encode("utf-8")).digest()
            bucket = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) else -1.0
            v[bucket] += sign
        n = np.linalg.norm(v)
        if n > 0:
            v /= n
        return v

    def encode(self, texts, batch_size=32, **_):
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim


class Embedder:
    """Generates dense vector embeddings for text inputs."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        normalize: bool = True,
    ):
        """
        Args:
            model_name: HuggingFace model id. all-MiniLM-L6-v2 is a good default
                (384-dim, ~80MB, fast, strong on STS benchmarks).
            device: 'cpu' or 'cuda'. Use 'cuda' in production if GPU available.
            normalize: If True, L2-normalize vectors so dot-product == cosine sim.
                This lets us use FAISS's IndexFlatIP for cosine similarity.
        """
        logger.info("Loading embedding model: %s", model_name)
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name, device=device)
            self.backend = "sentence-transformers"
        except Exception as e:
            logger.warning(
                "Could not load %s (%s). Falling back to hashing embedder. "
                "Quality will be lower but the pipeline is functional.",
                model_name, e.__class__.__name__,
            )
            self.model = _HashingEmbedder(dim=384)
            self.backend = "hashing-fallback"
        self.dim = self.model.get_sentence_embedding_dimension()
        self.normalize = normalize
        logger.info("Embedder ready. backend=%s dim=%d", self.backend, self.dim)

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode a list of texts into a (N, dim) float32 numpy array.

        Batched internally — the caller doesn't need to worry about batching.
        Returns float32 because FAISS requires float32.
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if self.backend == "sentence-transformers":
            vectors = self.model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        else:
            # Hashing fallback already L2-normalizes per vector.
            vectors = self.model.encode(texts, batch_size=batch_size)
        return vectors.astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        """Convenience wrapper for single-text encoding. Returns shape (dim,)."""
        return self.encode([text])[0]
