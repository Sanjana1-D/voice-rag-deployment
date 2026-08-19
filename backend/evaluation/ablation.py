"""
Ablation experiments — Section 12.3:

  | Experiment              | What It Shows                       |
  | Dense only               | Baseline semantic retrieval         |
  | BM25 only                 | Lexical baseline                    |
  | Dense + BM25               | Hybrid benefit                     |
  | Hybrid + reranker            | Reranking benefit                |
  | Single chunk strategy         | Baseline chunking              |
  | Multi-strategy chunking        | Chunking improvement          |
  | Guardrails off/on                | Safety and groundedness improvement |

Each row is one retrieval (or generation) configuration scored with the
exact same `retrieval_metrics.evaluate_retrieval()` /
`generation_metrics.evaluate_generation_result()` functions every other
part of this evaluation module uses — one scoring implementation, seven
configurations run through it, not seven separate ad-hoc comparisons.

"Single chunk strategy" is scored against `ChunkStrategy.METADATA_AWARE`
specifically (not an arbitrary choice — Section 6's own design doc
argues METADATA_AWARE is the strategy best suited to structured MSMARCO-XI
passages, so it is the fairest "best single strategy" baseline to compare
multi-strategy chunking against, rather than picking one arbitrarily or
averaging across all four). Uses `HybridRetriever.retrieve_dense()`'s
`chunk_strategy` filter, added in this phase specifically to make this
row runnable (see backend/retrieval/hybrid_retriever.py's own comment on
that change) — this ablation row is therefore dense-only by construction
(BM25's index isn't strategy-partitioned; see that same comment), a
scoping decision stated here plainly rather than silently narrowed.

"Guardrails off/on" compares end-to-end generation outcomes (not
retrieval) with Phase 8's guardrail checks skipped entirely (`answer =
generate_grounded_answer(...)` called directly) versus the full
orchestrator path (`run_text_query()`, guardrails included) — the
difference in `refusal_accuracy_unsupported` between the two runs is the
guardrail layer's own, directly-measured contribution, not inferred.
"""
from __future__ import annotations

from pydantic import BaseModel

from backend.chunking.schema import ChunkStrategy
from backend.evaluation.generation_metrics import (
    AggregateGenerationMetrics,
    aggregate_generation_metrics,
    evaluate_generation_result,
)
from backend.evaluation.query_set import BenchmarkQuery
from backend.evaluation.retrieval_metrics import (
    AggregateRetrievalMetrics,
    aggregate_retrieval_metrics,
    evaluate_retrieval,
)
from backend.generation.generator import generate_grounded_answer
from backend.guardrails.input_validation import QueryRequest
from backend.pipeline.orchestrator import VoiceRAGOrchestrator
from backend.pipeline.schema import PipelineResponse, PipelineStatus


class RetrievalAblationRow(BaseModel):
    name: str
    description: str
    metrics: AggregateRetrievalMetrics


class GenerationAblationRow(BaseModel):
    name: str
    description: str
    metrics: AggregateGenerationMetrics


def _retrieval_ablation_row(
    name: str, description: str, queries: list[BenchmarkQuery], ranked_ids_by_query: dict[str, list[str]], k: int
) -> RetrievalAblationRow | None:
    scores = []
    for q in queries:
        if not q.relevant_chunk_ids:
            continue  # adversarial queries have no ground truth — see retrieval_metrics.py's module docstring
        result = evaluate_retrieval(q.query_id, ranked_ids_by_query.get(q.query_id, []), q.relevant_chunk_ids, k)
        if result is not None:
            scores.append(result)
    if not scores:
        return None
    return RetrievalAblationRow(name=name, description=description, metrics=aggregate_retrieval_metrics(scores, k))


def run_retrieval_ablations(
    orchestrator: VoiceRAGOrchestrator, queries: list[BenchmarkQuery], *, k: int = 5
) -> list[RetrievalAblationRow]:
    """Runs the first five ablation rows (Dense only / BM25 only /
    Dense+BM25 / Hybrid+reranker / Single chunk strategy) against every
    query that has ground truth. Skips a language entirely (with no
    error) if that language has no BM25 index loaded, since a fair
    dense-vs-sparse comparison isn't possible without both — languages
    present in `orchestrator.hybrid_retriever.bm25_indexes` only."""
    retriever = orchestrator.hybrid_retriever
    available_languages = set(retriever.bm25_indexes.keys())
    scoped_queries = [q for q in queries if q.language in available_languages]

    dense_ranked: dict[str, list[str]] = {}
    sparse_ranked: dict[str, list[str]] = {}
    hybrid_ranked: dict[str, list[str]] = {}
    reranked_ranked: dict[str, list[str]] = {}
    single_strategy_ranked: dict[str, list[str]] = {}

    for q in scoped_queries:
        dense = retriever.retrieve_dense(q.query_text, q.language, top_k=20)
        sparse = retriever.retrieve_sparse(q.query_text, q.language, top_k=20)
        hybrid = retriever.retrieve_hybrid(q.query_text, q.language, dense_top_k=20, sparse_top_k=20, fusion_top_n=10)
        reranked = orchestrator.reranker.rerank(q.query_text, hybrid, top_k=5)
        single_strategy = retriever.retrieve_dense(
            q.query_text, q.language, top_k=20, chunk_strategy=ChunkStrategy.METADATA_AWARE.value
        )

        dense_ranked[q.query_id] = [sc.chunk.metadata.chunk_id for sc in dense]
        sparse_ranked[q.query_id] = [sc.chunk.metadata.chunk_id for sc in sparse]
        hybrid_ranked[q.query_id] = [sc.chunk.metadata.chunk_id for sc in hybrid]
        reranked_ranked[q.query_id] = [sc.chunk.metadata.chunk_id for sc in reranked]
        single_strategy_ranked[q.query_id] = [sc.chunk.metadata.chunk_id for sc in single_strategy]

    rows = [
        _retrieval_ablation_row("dense_only", "Baseline semantic retrieval", scoped_queries, dense_ranked, k),
        _retrieval_ablation_row("bm25_only", "Lexical baseline", scoped_queries, sparse_ranked, k),
        _retrieval_ablation_row("dense_plus_bm25", "Hybrid (RRF-fused) benefit over either alone", scoped_queries, hybrid_ranked, k),
        _retrieval_ablation_row("hybrid_plus_reranker", "Reranking benefit on top of hybrid fusion", scoped_queries, reranked_ranked, k),
        _retrieval_ablation_row(
            "single_strategy_metadata_aware",
            "Baseline chunking: METADATA_AWARE only, dense retrieval (see module docstring for why this strategy and why dense-only)",
            scoped_queries, single_strategy_ranked, k,
        ),
        _retrieval_ablation_row("multi_strategy_dense", "Chunking improvement: all four strategies mixed, dense retrieval", scoped_queries, dense_ranked, k),
    ]
    return [r for r in rows if r is not None]


def run_guardrail_ablation(
    orchestrator: VoiceRAGOrchestrator, queries: list[BenchmarkQuery]
) -> list[GenerationAblationRow]:
    """Guardrails-off: retrieval + Phase 6 rerank + Phase 7 generation
    called directly, bypassing every Phase 8 check entirely (not just
    disabling one guardrail — the full off/on contrast Section 12.3 asks
    for). Guardrails-on: the real run_text_query() path, identical to
    every other part of this benchmark."""
    available_languages = set(orchestrator.hybrid_retriever.bm25_indexes.keys())
    scoped_queries = [q for q in queries if q.language in available_languages]

    guardrails_off_results = []
    guardrails_on_results = []

    for q in scoped_queries:
        evidence = orchestrator.reranker.rerank(
            q.query_text,
            orchestrator.hybrid_retriever.retrieve_hybrid(q.query_text, q.language, fusion_top_n=10),
            top_k=5,
        )
        raw_answer = generate_grounded_answer(orchestrator.answer_generator, q.query_text, q.language, evidence)
        off_response = PipelineResponse(
            request_id=f"ablation-off-{q.query_id}",
            status=PipelineStatus.SUCCESS if raw_answer.should_answer else PipelineStatus.REFUSED,
            language=q.language,
            answer=raw_answer.answer if raw_answer.should_answer else None,
            grounded=raw_answer.grounded,
            sources=raw_answer.sources,
            error_message=None if raw_answer.should_answer else "generator declined without guardrails",
        )
        guardrails_off_results.append(evaluate_generation_result(q, off_response))

        on_response = orchestrator.run_text_query(QueryRequest(query_text=q.query_text, language=q.language))
        guardrails_on_results.append(evaluate_generation_result(q, on_response))

    rows = []
    if guardrails_off_results:
        rows.append(
            GenerationAblationRow(
                name="guardrails_off",
                description="Retrieval + generation only, Phase 8 checks entirely bypassed",
                metrics=aggregate_generation_metrics(guardrails_off_results),
            )
        )
    if guardrails_on_results:
        rows.append(
            GenerationAblationRow(
                name="guardrails_on",
                description="Full orchestrator path (Phase 9), all Phase 8 guardrails active",
                metrics=aggregate_generation_metrics(guardrails_on_results),
            )
        )
    return rows
