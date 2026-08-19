"""
Unit tests for Phase 5 — RRF fusion and hybrid retrieval (Section 7.3).

Run: pytest tests/test_fusion_and_hybrid.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.chunking.schema import Chunk, ChunkMetadata, ChunkStrategy, make_chunk_id, make_passage_id  # noqa: E402
from backend.retrieval.bm25_index import BM25Index  # noqa: E402
from backend.retrieval.embeddings import HashingEmbeddingProvider  # noqa: E402
from backend.retrieval.fusion import reciprocal_rank_fusion  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.retrieval.vector_store import QdrantVectorStore  # noqa: E402


def make_chunk(text: str, position: int, *, language: str = "hi", query_id: int = 1) -> Chunk:
    passage_id = make_passage_id(language, query_id, position)
    metadata = ChunkMetadata(
        chunk_id=make_chunk_id(passage_id, ChunkStrategy.METADATA_AWARE, 0),
        passage_id=passage_id,
        language=language,
        target_lang="hin_Deva",
        chunk_strategy=ChunkStrategy.METADATA_AWARE,
        chunk_position=0,
        query_id=query_id,
        query_type="DESCRIPTION",
        is_selected_passage=True,
        source_field="Translated_passages",
        char_start=0,
        char_end=len(text),
    )
    return Chunk(metadata=metadata, text=text)


class TestReciprocalRankFusion:
    def test_single_list_preserves_order(self):
        result = reciprocal_rank_fusion([["a", "b", "c"]])
        assert [doc_id for doc_id, _ in result] == ["a", "b", "c"]

    def test_document_in_both_lists_ranks_above_document_in_one(self):
        dense = ["a", "b", "c"]
        sparse = ["b", "d", "e"]
        result = reciprocal_rank_fusion([dense, sparse])
        ranked_ids = [doc_id for doc_id, _ in result]
        # 'b' appears in both lists -> should outrank 'a' (dense-only, rank 1)
        # and 'd' (sparse-only, rank 2), even though neither is literally
        # ranked below b in either single list.
        assert ranked_ids.index("b") < ranked_ids.index("a")
        assert ranked_ids.index("b") < ranked_ids.index("d")

    def test_top_rank_in_every_list_scores_highest(self):
        result = reciprocal_rank_fusion([["x", "y"], ["x", "z"]])
        assert result[0][0] == "x"

    def test_score_formula_matches_definition(self):
        # k=60 default; single list, single doc at rank 1 -> score = 1/(60+1)
        result = reciprocal_rank_fusion([["only_doc"]], k=60)
        assert abs(result[0][1] - 1 / 61) < 1e-9

    def test_weights_change_which_list_dominates(self):
        dense = ["a", "b"]
        sparse = ["b", "a"]
        # heavily favor sparse -> 'b' (sparse's rank-1) should win
        result = reciprocal_rank_fusion([dense, sparse], weights=[0.01, 10.0])
        assert result[0][0] == "b"

    def test_mismatched_weights_length_raises(self):
        with pytest.raises(ValueError):
            reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])

    def test_empty_lists_return_empty_result(self):
        assert reciprocal_rank_fusion([[], []]) == []

    def test_disjoint_lists_still_fuse_without_error(self):
        result = reciprocal_rank_fusion([["a", "b"], ["c", "d"]])
        assert {doc_id for doc_id, _ in result} == {"a", "b", "c", "d"}

    def test_deterministic_tie_break_order(self):
        # two docs with genuinely identical fused scores (each appears
        # once, at the same rank, in separate lists) — result should be
        # stable across repeated calls, not order-random.
        result1 = reciprocal_rank_fusion([["a"], ["b"]])
        result2 = reciprocal_rank_fusion([["a"], ["b"]])
        assert result1 == result2


class TestHybridRetriever:
    def _build_retriever(self) -> HybridRetriever:
        provider = HashingEmbeddingProvider(dim=32)
        chunks = [
            make_chunk("The capital of India is New Delhi.", 0, query_id=1),
            make_chunk("The Indian constitution was drafted by Ambedkar.", 1, query_id=2),
            make_chunk("Bananas are a yellow tropical fruit.", 2, query_id=3),
        ]
        vectors = provider.embed([f"passage: {c.text}" for c in chunks])

        store = QdrantVectorStore("hybrid_test", vector_size=32, path=":memory:")
        store.create_collection()
        store.upsert_chunks(chunks, vectors)

        bm25 = BM25Index.build(chunks)
        return HybridRetriever(store, provider, {"hi": bm25})

    def test_dense_only_returns_scored_chunks(self):
        retriever = self._build_retriever()
        results = retriever.retrieve_dense("capital of India", "hi", top_k=3)
        assert len(results) > 0
        assert all(sc.source == "dense" for sc in results)

    def test_sparse_only_returns_scored_chunks(self):
        retriever = self._build_retriever()
        results = retriever.retrieve_sparse("Ambedkar", "hi", top_k=3)
        assert len(results) == 1
        assert results[0].source == "sparse"
        assert "Ambedkar" in results[0].chunk.text

    def test_sparse_raises_for_unknown_language(self):
        retriever = self._build_retriever()
        with pytest.raises(ValueError):
            retriever.retrieve_sparse("query", "kn", top_k=3)  # only "hi" was loaded

    def test_hybrid_combines_both_signals(self):
        retriever = self._build_retriever()
        results = retriever.retrieve_hybrid("Ambedkar constitution", "hi", fusion_top_n=3)
        assert len(results) > 0
        assert all(sc.source == "hybrid" for sc in results)
        # the Ambedkar passage should be the top hybrid result — it's the
        # only exact lexical match AND should be dense-relevant too
        assert "Ambedkar" in results[0].chunk.text

    def test_hybrid_respects_fusion_top_n(self):
        retriever = self._build_retriever()
        results = retriever.retrieve_hybrid("India capital fruit constitution", "hi", fusion_top_n=1)
        assert len(results) <= 1

    def test_hybrid_result_chunks_are_fully_populated(self):
        retriever = self._build_retriever()
        results = retriever.retrieve_hybrid("capital India", "hi", fusion_top_n=3)
        for sc in results:
            assert sc.chunk.metadata.language == "hi"
            assert sc.chunk.text  # not empty/reconstructed wrong
