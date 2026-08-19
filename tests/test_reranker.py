"""
Unit tests for Phase 6 — reranking (Section 7.4).

Run: pytest tests/test_reranker.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.chunking.schema import Chunk, ChunkMetadata, ChunkStrategy, make_chunk_id, make_passage_id  # noqa: E402
from backend.retrieval.bm25_index import BM25Index  # noqa: E402
from backend.retrieval.embeddings import HashingEmbeddingProvider  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever, ScoredChunk  # noqa: E402
from backend.retrieval.reranker import (  # noqa: E402
    LexicalOverlapReranker,
    benchmark_reranker_latency,
    get_reranker,
    retrieve_top_evidence,
)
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


def make_scored_chunk(text: str, position: int, score: float = 0.0) -> ScoredChunk:
    return ScoredChunk(chunk=make_chunk(text, position), score=score, source="hybrid")


class TestLexicalOverlapReranker:
    def test_scores_relevant_text_higher(self):
        reranker = LexicalOverlapReranker()
        scores = reranker.score(
            "capital of India",
            ["The capital of India is New Delhi.", "Bananas are a yellow tropical fruit."],
        )
        assert scores[0] > scores[1]

    def test_score_returns_one_value_per_text_in_order(self):
        reranker = LexicalOverlapReranker()
        texts = ["a", "b", "c"]
        scores = reranker.score("query", texts)
        assert len(scores) == len(texts)

    def test_rerank_sorts_by_score_descending(self):
        reranker = LexicalOverlapReranker()
        candidates = [
            make_scored_chunk("Bananas are a yellow tropical fruit.", 0),
            make_scored_chunk("The capital of India is New Delhi.", 1),
        ]
        results = reranker.rerank("capital of India", candidates, top_k=2)
        assert "capital of India" in results[0].chunk.text
        assert results[0].source == "reranked"

    def test_rerank_respects_top_k(self):
        reranker = LexicalOverlapReranker()
        candidates = [make_scored_chunk(f"text number {i}", i) for i in range(10)]
        results = reranker.rerank("text", candidates, top_k=3)
        assert len(results) == 3

    def test_rerank_empty_candidates_returns_empty(self):
        reranker = LexicalOverlapReranker()
        assert reranker.rerank("query", [], top_k=5) == []

    def test_factory_returns_lexical_overlap_reranker(self):
        reranker = get_reranker("lexical_overlap_dev")
        assert isinstance(reranker, LexicalOverlapReranker)

    def test_factory_rejects_unknown_reranker(self):
        with pytest.raises(ValueError):
            get_reranker("not_a_real_reranker")


class TestRetrieveTopEvidence:
    def _build_retriever(self) -> HybridRetriever:
        provider = HashingEmbeddingProvider(dim=32)
        chunks = [
            make_chunk("The capital of India is New Delhi.", 0, query_id=1),
            make_chunk("The Indian constitution was drafted by Ambedkar.", 1, query_id=2),
            make_chunk("Bananas are a yellow tropical fruit.", 2, query_id=3),
        ]
        vectors = provider.embed([f"passage: {c.text}" for c in chunks])

        store = QdrantVectorStore("rerank_test", vector_size=32, path=":memory:")
        store.create_collection()
        store.upsert_chunks(chunks, vectors)

        bm25 = BM25Index.build(chunks)
        return HybridRetriever(store, provider, {"hi": bm25})

    def test_full_pipeline_returns_reranked_evidence(self):
        retriever = self._build_retriever()
        reranker = LexicalOverlapReranker()
        evidence = retrieve_top_evidence(retriever, reranker, "Ambedkar constitution", "hi", final_top_k=2)
        assert len(evidence) <= 2
        assert all(sc.source == "reranked" for sc in evidence)
        assert "Ambedkar" in evidence[0].chunk.text

    def test_final_top_k_smaller_than_fusion_top_n(self):
        retriever = self._build_retriever()
        reranker = LexicalOverlapReranker()
        evidence = retrieve_top_evidence(retriever, reranker, "India", "hi", fusion_top_n=10, final_top_k=1)
        assert len(evidence) == 1


class TestBenchmarkRerankerLatency:
    def test_returns_expected_keys(self):
        reranker = LexicalOverlapReranker()
        result = benchmark_reranker_latency(reranker, "query text", ["doc one", "doc two"], repeats=3)
        assert set(result.keys()) == {"reranker", "num_candidates", "repeats", "mean_ms", "p50_ms", "p95_ms", "max_ms"}

    def test_num_candidates_reflects_input(self):
        reranker = LexicalOverlapReranker()
        result = benchmark_reranker_latency(reranker, "q", ["a", "b", "c"], repeats=2)
        assert result["num_candidates"] == 3

    def test_repeats_reflected_in_output(self):
        reranker = LexicalOverlapReranker()
        result = benchmark_reranker_latency(reranker, "q", ["a"], repeats=7)
        assert result["repeats"] == 7

    def test_empty_texts_raises(self):
        reranker = LexicalOverlapReranker()
        with pytest.raises(ValueError):
            benchmark_reranker_latency(reranker, "q", [], repeats=3)

    def test_latencies_are_non_negative(self):
        reranker = LexicalOverlapReranker()
        result = benchmark_reranker_latency(reranker, "q", ["a", "b"], repeats=3)
        assert result["mean_ms"] >= 0
        assert result["p50_ms"] >= 0
        assert result["p95_ms"] >= result["p50_ms"] or result["repeats"] == 1
