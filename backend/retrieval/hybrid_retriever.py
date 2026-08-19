"""
Hybrid retrieval (Section 7, the full diagram):

    QUERY -> Dense Top-K + BM25 Top-K -> RRF -> Top-N Candidates -> [Phase 6: RERANKER]

`HybridRetriever` exposes dense-only, sparse-only, and fused retrieval as
three separate methods (not just one "hybrid" entrypoint) specifically
because Section 12.3's ablation table needs "Dense only" and "BM25 only"
as independently runnable baselines, not just log lines inside a combined
call.

Retrieval is scoped to one language per call: the BM25 index is built
per-language (Phase 4), and dense search is restricted with a Qdrant
payload filter on `language` for a fair, apples-to-apples comparison
against BM25's necessarily language-scoped results — mixing languages
into one candidate list would make the fusion's rank positions
incomparable across query languages.
"""
from __future__ import annotations

from dataclasses import dataclass

from backend.chunking.schema import Chunk
from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.embeddings import EmbeddingProvider
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.vector_store import QdrantVectorStore, build_filter, chunk_from_payload


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    source: str  # "dense" | "sparse" | "hybrid" — which retrieval path produced this score


class HybridRetriever:
    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedding_provider: EmbeddingProvider,
        bm25_indexes: dict[str, BM25Index],
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.bm25_indexes = bm25_indexes

    def embed_query(self, query: str) -> list[float]:
        """Split out of retrieve_dense() in Phase 13, specifically to close
        a gap Phase 9's own schema.py docstring flagged explicitly:
        "embedding_ms is deliberately always None in this phase [9]:
        HybridRetriever.retrieve_dense() couples query-embedding
        computation with the Qdrant search call in one method... a
        reasonable Phase 13 (Optimization) candidate: refactor
        retrieve_dense() into embed_query() + search_vector() to close it
        without double-computing the embedding." That is exactly this
        change. `retrieve_dense()` below now composes embed_query() +
        search_by_vector() rather than doing both inline, so a caller that
        wants embedding_ms and dense_retrieval_ms as two independent
        measurements (the orchestrator, Phase 9's `retrieve_dense()` stage
        method) can call them separately without embedding the query
        twice — the exact "wasteful double-embed" trap that schema.py's
        docstring specifically said to avoid."""
        return self.embedding_provider.embed([f"query: {query}"])[0]

    def search_by_vector(
        self, query_vector: list[float], language: str, top_k: int = 20, *, chunk_strategy: str | None = None
    ) -> list[ScoredChunk]:
        """The Qdrant-search half of what retrieve_dense() used to do in
        one step — see embed_query()'s docstring for why this was split
        out. Takes an already-computed vector, so calling this alone never
        re-embeds anything."""
        results = self.vector_store.search(
            query_vector, top_k=top_k, query_filter=build_filter(language=language, chunk_strategy=chunk_strategy)
        )
        return [ScoredChunk(chunk_from_payload(r.payload), float(r.score), "dense") for r in results]

    def retrieve_dense(
        self, query: str, language: str, top_k: int = 20, *, chunk_strategy: str | None = None
    ) -> list[ScoredChunk]:
        """`chunk_strategy` is optional and additive (Phase 12): filters
        candidates to one Strategy (Section 12.3's "Single chunk strategy"
        ablation row) instead of the default "all four strategies mixed"
        behavior every earlier phase's calls here already rely on —
        omitting it (the default) preserves that exact prior behavior, so
        no existing caller changes.

        As of Phase 13, this is a thin composition of embed_query() +
        search_by_vector() (see their docstrings) — kept as one method
        because most callers (every phase before 13, and most call sites
        within this one) genuinely want "embed and search" as a single
        step and shouldn't have to know or care that it's two operations
        internally; only the orchestrator's timing-conscious stage method
        needs the split, and calls the two halves directly instead of this
        wrapper."""
        query_vector = self.embed_query(query)
        return self.search_by_vector(query_vector, language, top_k, chunk_strategy=chunk_strategy)

    def retrieve_sparse(self, query: str, language: str, top_k: int = 20) -> list[ScoredChunk]:
        index = self.bm25_indexes.get(language)
        if index is None:
            raise ValueError(f"No BM25 index loaded for language={language!r}. Loaded: {list(self.bm25_indexes)}")
        results = index.search(query, top_k=top_k)
        return [ScoredChunk(chunk, score, "sparse") for chunk, score in results if chunk is not None]

    def retrieve_hybrid(
        self,
        query: str,
        language: str,
        *,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        fusion_top_n: int = 10,
        rrf_k: int = 60,
        weights: list[float] | None = None,
    ) -> list[ScoredChunk]:
        dense_results = self.retrieve_dense(query, language, top_k=dense_top_k)
        sparse_results = self.retrieve_sparse(query, language, top_k=sparse_top_k)

        dense_ranked_ids = [sc.chunk.metadata.chunk_id for sc in dense_results]
        sparse_ranked_ids = [sc.chunk.metadata.chunk_id for sc in sparse_results]

        fused = reciprocal_rank_fusion([dense_ranked_ids, sparse_ranked_ids], k=rrf_k, weights=weights)

        lookup: dict[str, Chunk] = {}
        for sc in dense_results + sparse_results:
            lookup.setdefault(sc.chunk.metadata.chunk_id, sc.chunk)

        top = fused[:fusion_top_n]
        return [ScoredChunk(lookup[doc_id], score, "hybrid") for doc_id, score in top if doc_id in lookup]
