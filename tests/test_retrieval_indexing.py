"""
Unit tests for Phase 3 — embeddings and Qdrant indexing.

Run: pytest tests/test_retrieval_indexing.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.chunking.schema import Chunk, ChunkMetadata, ChunkStrategy, make_chunk_id, make_passage_id  # noqa: E402
from backend.retrieval.embeddings import HashingEmbeddingProvider, get_embedding_provider  # noqa: E402
from backend.retrieval.vector_store import QdrantVectorStore, build_filter  # noqa: E402


def make_chunk(text: str, position: int, *, language: str = "hi", strategy: ChunkStrategy = ChunkStrategy.METADATA_AWARE, query_id: int = 1) -> Chunk:
    passage_id = make_passage_id(language, query_id, 0)
    metadata = ChunkMetadata(
        chunk_id=make_chunk_id(passage_id, strategy, position),
        passage_id=passage_id,
        language=language,
        target_lang="hin_Deva",
        chunk_strategy=strategy,
        chunk_position=position,
        query_id=query_id,
        query_type="DESCRIPTION",
        is_selected_passage=True,
        source_field="Translated_passages",
        char_start=0,
        char_end=len(text),
    )
    return Chunk(metadata=metadata, text=text)


class TestHashingEmbeddingProvider:
    def test_deterministic(self):
        p = HashingEmbeddingProvider(dim=64)
        v1 = p.embed(["hello world"])
        v2 = p.embed(["hello world"])
        assert np.allclose(v1, v2)

    def test_correct_output_shape(self):
        p = HashingEmbeddingProvider(dim=64)
        vecs = p.embed(["a", "b", "c"])
        assert vecs.shape == (3, 64)

    def test_rows_are_unit_normalized(self):
        p = HashingEmbeddingProvider(dim=64)
        vecs = p.embed(["some non-empty text here"])
        assert abs(float(np.linalg.norm(vecs[0])) - 1.0) < 1e-6

    def test_empty_text_gives_zero_vector_not_error(self):
        p = HashingEmbeddingProvider(dim=64)
        vecs = p.embed([""])
        assert vecs.shape == (1, 64)
        assert np.allclose(vecs[0], 0.0)

    def test_empty_batch_returns_correct_shape(self):
        p = HashingEmbeddingProvider(dim=64)
        vecs = p.embed([])
        assert vecs.shape == (0, 64)

    def test_identical_text_more_similar_than_unrelated_text(self):
        p = HashingEmbeddingProvider(dim=256)
        a = p.embed(["the capital of India is New Delhi"])[0]
        b = p.embed(["the capital of India is New Delhi"])[0]
        c = p.embed(["bananas are a yellow tropical fruit"])[0]
        assert float(a @ b) > float(a @ c)

    def test_factory_returns_hashing_provider(self):
        p = get_embedding_provider("hashing_dev", dim=32)
        assert isinstance(p, HashingEmbeddingProvider)
        assert p.dim == 32

    def test_factory_rejects_unknown_provider(self):
        with pytest.raises(ValueError):
            get_embedding_provider("not_a_real_provider")


class TestQdrantVectorStore:
    def _store(self, dim: int = 8) -> QdrantVectorStore:
        store = QdrantVectorStore("test_collection", vector_size=dim, path=":memory:")
        store.create_collection()
        return store

    def test_create_collection_is_idempotent(self):
        store = self._store()
        store.create_collection()  # second call, recreate=False -> should not error
        assert store.count() == 0

    def test_upsert_and_count(self):
        store = self._store(dim=4)
        chunks = [make_chunk("text one", 0), make_chunk("text two", 1)]
        vectors = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        n = store.upsert_chunks(chunks, vectors)
        assert n == 2
        assert store.count() == 2

    def test_upsert_rejects_mismatched_lengths(self):
        store = self._store(dim=4)
        chunks = [make_chunk("only one chunk", 0)]
        vectors = np.zeros((2, 4), dtype=np.float32)  # 2 vectors for 1 chunk
        with pytest.raises(ValueError):
            store.upsert_chunks(chunks, vectors)

    def test_search_returns_nearest_neighbor_first(self):
        store = self._store(dim=3)
        chunks = [make_chunk("alpha", 0), make_chunk("beta", 1), make_chunk("gamma", 2)]
        vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        store.upsert_chunks(chunks, vectors)

        results = store.search(np.array([1, 0, 0], dtype=np.float32), top_k=1)
        assert len(results) == 1
        assert results[0].payload["text"] == "alpha"

    def test_search_respects_top_k(self):
        store = self._store(dim=3)
        chunks = [make_chunk(f"chunk {i}", i) for i in range(5)]
        vectors = np.random.RandomState(0).rand(5, 3).astype(np.float32)
        store.upsert_chunks(chunks, vectors)

        results = store.search(vectors[0], top_k=2)
        assert len(results) == 2

    def test_filtered_search_only_returns_matching_language(self):
        store = self._store(dim=3)
        chunks = [
            make_chunk("hindi text", 0, language="hi"),
            make_chunk("kannada text", 1, language="kn"),
        ]
        vectors = np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32)  # identical vectors, different payload
        store.upsert_chunks(chunks, vectors)

        results = store.search(np.array([1, 0, 0], dtype=np.float32), top_k=5, query_filter=build_filter(language="kn"))
        assert len(results) == 1
        assert results[0].payload["language"] == "kn"

    def test_reupserting_same_chunk_id_overwrites_not_duplicates(self):
        store = self._store(dim=3)
        chunk = make_chunk("original text", 0)
        v1 = np.array([[1, 0, 0]], dtype=np.float32)
        store.upsert_chunks([chunk], v1)
        assert store.count() == 1

        updated_chunk = make_chunk("updated text", 0)  # same chunk_id (same passage/strategy/position)
        v2 = np.array([[0, 1, 0]], dtype=np.float32)
        store.upsert_chunks([updated_chunk], v2)
        assert store.count() == 1  # still 1, not 2 — same point ID overwrote

        results = store.search(np.array([0, 1, 0], dtype=np.float32), top_k=1)
        assert results[0].payload["text"] == "updated text"

    def test_build_filter_combines_multiple_fields(self):
        f = build_filter(language="hi", chunk_strategy="semantic")
        assert len(f.must) == 2

    def test_build_filter_skips_none_values(self):
        f = build_filter(language="hi", chunk_strategy=None)
        assert len(f.must) == 1
