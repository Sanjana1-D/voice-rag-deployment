"""
Embedding providers for dense retrieval (Section 5, 7.1).

Two implementations behind one interface, same pattern as
backend/chunking/similarity.py's pluggable SimilarityFn:

  - SentenceTransformerEmbeddingProvider: the real thing. Loads
    EMBEDDING_MODEL (.env.example default: intfloat/multilingual-e5-base)
    via sentence-transformers. Requires huggingface.co access to fetch
    weights the first time — not available in this sandbox (see
    PROGRESS.md) — so it's lazy-imported and never instantiated here.
    Run it wherever you ran download_dataset.py.

  - HashingEmbeddingProvider: dependency-free, deterministic, offline.
    Feature-hashes token n-grams into a fixed-size vector (the classic
    "hashing trick" — no vocabulary, no training, no download). This is
    NOT a semantic embedding — cosine similarity under it correlates with
    lexical token overlap, not meaning, so it will systematically
    underperform a real multilingual embedding model on paraphrase or
    cross-lingual queries. It exists purely so build_embeddings.py,
    build_index.py, and the retrieval/reranking code built on top of them
    can be exercised end-to-end in this sandbox. Every artifact it
    produces is tagged "hashing_dev" (see EMBEDDING_PROVIDER_TAG below) so
    it's never confused for real retrieval quality numbers.

Swap providers via get_embedding_provider(name) — nothing downstream
should import a concrete class directly.
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class EmbeddingProvider(ABC):
    name: str  # short tag, stored alongside every embedding for provenance
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (len(texts), self.dim) float32 array, L2-normalized rows."""
        raise NotImplementedError


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Real multilingual embedding model. Requires network access to
    huggingface.co on first use (weight download, then cached)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-base") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise SystemExit(
                "sentence-transformers is required: pip install -r backend/requirements.txt"
            ) from exc

        self._model = SentenceTransformer(model_name)
        self.name = f"sentence_transformers:{model_name}"
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        # e5 models expect a "query: " / "passage: " prefix convention;
        # callers pass already-prefixed text (see build_embeddings.py) so
        # this provider stays a thin, swappable wrapper.
        vectors = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vectors.astype(np.float32)


class HashingEmbeddingProvider(EmbeddingProvider):
    """Offline, deterministic, dependency-free stand-in. See module docstring."""

    def __init__(self, dim: int = 384, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self.dim = dim
        self.ngram_range = ngram_range
        self.name = "hashing_dev"

    def _tokens(self, text: str) -> list[str]:
        words = _TOKEN_RE.findall(text.lower())
        tokens: list[str] = []
        lo, hi = self.ngram_range
        for n in range(lo, hi + 1):
            for i in range(len(words) - n + 1):
                tokens.append(" ".join(words[i : i + n]))
        return tokens

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in self._tokens(text):
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:8], "little") % self.dim
            sign = 1.0 if h[8] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._embed_one(t) for t in texts])


def get_embedding_provider(name: str = "hashing_dev", **kwargs) -> EmbeddingProvider:
    if name == "hashing_dev":
        return HashingEmbeddingProvider(**kwargs)
    if name == "sentence_transformers":
        return SentenceTransformerEmbeddingProvider(**kwargs)
    raise ValueError(f"Unknown embedding provider: {name!r}")
