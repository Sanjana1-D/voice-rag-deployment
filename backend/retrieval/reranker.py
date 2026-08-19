"""
Reranking (Section 7.4):
  - Take the fused top-N candidates.
  - Run a multilingual or appropriate cross-encoder reranker.
  - Keep only the strongest evidence passages for the generator.
  - Benchmark reranker latency so it does not undermine the latency target.

Same pattern as embeddings.py: one `Reranker` interface, a real
implementation and an offline dev stand-in.

  - CrossEncoderReranker: the real thing (RERANKER_MODEL in .env.example
    defaults to BAAI/bge-reranker-v2-m3). Jointly encodes (query, passage)
    pairs through a single transformer — that joint attention over both
    texts together is what makes a cross-encoder more accurate than
    comparing two separately-computed embeddings, and also why it's too
    slow to run over the whole corpus and is only ever applied to the
    fused top-N candidates. Needs huggingface.co access.

  - LexicalOverlapReranker: dependency-free offline stand-in, reusing the
    same Unicode-category-aware bag-of-words cosine similarity already
    built (and Devanagari-matra-bug-fixed) for Strategy A chunking. This
    is explicitly NOT a cross-encoder — it scores query and passage
    independently via token overlap, with no joint attention, so it will
    not reproduce a real reranker's accuracy gain. It exists so the
    rerank -> top-5-evidence step of the pipeline can be exercised and
    latency-benchmarked in this sandbox. Tagged "lexical_overlap_dev".
"""
from __future__ import annotations

import statistics
import time
from abc import ABC, abstractmethod

from backend.chunking.similarity import bag_of_words_cosine_similarity
from backend.retrieval.hybrid_retriever import HybridRetriever, ScoredChunk


class Reranker(ABC):
    name: str

    @abstractmethod
    def score(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text, same order as input, higher = more relevant."""
        raise NotImplementedError

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int = 5) -> list[ScoredChunk]:
        if not candidates:
            return []
        texts = [sc.chunk for sc in candidates]
        scores = self.score(query, [c.text for c in texts])
        paired = sorted(zip(texts, scores), key=lambda pair: -pair[1])[:top_k]
        return [ScoredChunk(chunk=chunk, score=float(score), source="reranked") for chunk, score in paired]


class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise SystemExit(
                "sentence-transformers is required: pip install -r backend/requirements.txt"
            ) from exc

        self._model = CrossEncoder(model_name)
        self.name = f"cross_encoder:{model_name}"

    def score(self, query: str, texts: list[str]) -> list[float]:
        pairs = [[query, t] for t in texts]
        scores = self._model.predict(pairs)
        return [float(s) for s in scores]


class LexicalOverlapReranker(Reranker):
    """Offline dev stand-in. See module docstring for what this does and
    does NOT capture relative to a real cross-encoder."""

    def __init__(self) -> None:
        self.name = "lexical_overlap_dev"

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [bag_of_words_cosine_similarity(query, t) for t in texts]


def get_reranker(name: str = "lexical_overlap_dev", **kwargs) -> Reranker:
    if name == "lexical_overlap_dev":
        return LexicalOverlapReranker(**kwargs)
    if name == "cross_encoder":
        return CrossEncoderReranker(**kwargs)
    raise ValueError(f"Unknown reranker: {name!r}")


def retrieve_top_evidence(
    hybrid_retriever: HybridRetriever,
    reranker: Reranker,
    query: str,
    language: str,
    *,
    fusion_top_n: int = 20,
    final_top_k: int = 5,
    dense_top_k: int = 20,
    sparse_top_k: int = 20,
) -> list[ScoredChunk]:
    """The full Section 7 diagram in one call:
    QUERY -> Dense Top-K + BM25 Top-K -> RRF -> Top-N Candidates -> RERANKER -> Top-5 Evidence.
    Deliberately a free function, not a method on HybridRetriever or
    Reranker — Phase 9's orchestrator will own actual pipeline wiring
    (with guardrails, timeouts, fallbacks around each stage); this is the
    minimal composition needed to exercise and test Phase 6 on its own.
    """
    candidates = hybrid_retriever.retrieve_hybrid(
        query, language, dense_top_k=dense_top_k, sparse_top_k=sparse_top_k, fusion_top_n=fusion_top_n
    )
    return reranker.rerank(query, candidates, top_k=final_top_k)


def benchmark_reranker_latency(reranker: Reranker, query: str, texts: list[str], repeats: int = 5) -> dict:
    """Section 7.4: "Benchmark reranker latency so it does not undermine
    the latency target." Measures wall-clock time of reranker.score() —
    the expensive part — over `repeats` runs against the same candidate
    set, and reports percentiles. This is a per-stage micro-benchmark;
    full end-to-end percentile tracking across every pipeline stage
    (Section 11) is Phase 9/13's job, not duplicated here.
    """
    if not texts:
        raise ValueError("Cannot benchmark with an empty candidate list.")

    latencies_ms: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        reranker.score(query, texts)
        latencies_ms.append((time.perf_counter() - start) * 1000)

    sorted_latencies = sorted(latencies_ms)

    def pct(p: float) -> float:
        idx = min(len(sorted_latencies) - 1, int(round(p * (len(sorted_latencies) - 1))))
        return round(sorted_latencies[idx], 3)

    return {
        "reranker": reranker.name,
        "num_candidates": len(texts),
        "repeats": repeats,
        "mean_ms": round(statistics.mean(latencies_ms), 3),
        "p50_ms": pct(0.50),
        "p95_ms": pct(0.95),
        "max_ms": round(max(latencies_ms), 3),
    }
