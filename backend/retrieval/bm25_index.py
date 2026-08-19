"""
BM25 sparse retrieval (Section 7.2) over the same chunk corpus used for
dense retrieval — same chunk_ids, so Phase 5's RRF fusion can join the two
ranked lists directly.

Persistence is split in two, deliberately: the pickled BM25Okapi + the
corpus's chunk_id order (small, fast to load) versus the actual chunk
text/metadata, which stays in data/processed/chunks/ as the single source
of truth (same join-by-chunk_id pattern build_index.py uses for
chunks+embeddings) rather than being duplicated into the BM25 pickle.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from backend.chunking.schema import Chunk
from backend.retrieval.text_normalize import normalize_and_tokenize


class BM25Index:
    def __init__(self, bm25: BM25Okapi, chunk_ids: list[str], chunks_by_id: Optional[dict[str, Chunk]] = None) -> None:
        self.bm25 = bm25
        self.chunk_ids = chunk_ids
        self._chunks_by_id = chunks_by_id or {}

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "BM25Index":
        if not chunks:
            raise ValueError("Cannot build a BM25 index from an empty chunk list.")
        tokenized_corpus = [normalize_and_tokenize(c.text) for c in chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        chunk_ids = [c.metadata.chunk_id for c in chunks]
        chunks_by_id = {c.metadata.chunk_id: c for c in chunks}
        return cls(bm25, chunk_ids, chunks_by_id)

    def attach_chunks(self, chunks: list[Chunk]) -> None:
        """Populate (or refresh) the chunk_id -> Chunk lookup after loading
        a persisted index, whose pickle intentionally doesn't carry chunk
        text/metadata (see module docstring)."""
        self._chunks_by_id = {c.metadata.chunk_id: c for c in chunks}

    def search_ids(self, query: str, top_k: int = 10, min_score: float = 0.0) -> list[tuple[str, float]]:
        """Returns (chunk_id, score) pairs, no chunk lookup required —
        this is what Phase 5's fusion consumes."""
        tokens = normalize_and_tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = np.argsort(scores)[::-1]

        results: list[tuple[str, float]] = []
        for idx in order:
            score = float(scores[idx])
            if score <= min_score:
                break  # scores are sorted descending, so we can stop early
            results.append((self.chunk_ids[idx], score))
            if len(results) >= top_k:
                break
        return results

    def search(self, query: str, top_k: int = 10, min_score: float = 0.0) -> list[tuple[Optional[Chunk], float]]:
        """Returns (Chunk, score) pairs. Chunk is None if attach_chunks()
        wasn't called and the id isn't in the lookup — callers that only
        need scores/ids should use search_ids instead."""
        return [(self._chunks_by_id.get(cid), score) for cid, score in self.search_ids(query, top_k, min_score)]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"bm25": self.bm25, "chunk_ids": self.chunk_ids}, f)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        with path.open("rb") as f:
            data = pickle.load(f)
        return cls(data["bm25"], data["chunk_ids"])

    def __len__(self) -> int:
        return len(self.chunk_ids)


def load_bm25_for_language(language: str, *, bm25_dir: Path, chunks_dir: Path) -> BM25Index:
    """Load a persisted per-language index and reattach chunk text/metadata
    by reading data/processed/chunks/<language>/*.jsonl — the join-by-id
    pattern shared with build_index.py's load_pair()."""
    index = BM25Index.load(bm25_dir / f"{language}.pkl")

    lang_dir = chunks_dir / language
    chunks: list[Chunk] = []
    for f in sorted(lang_dir.glob("*.jsonl")):
        with f.open("r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if line:
                    chunks.append(Chunk.model_validate(json.loads(line)))
    index.attach_chunks(chunks)
    return index
