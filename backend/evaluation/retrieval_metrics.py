"""
Retrieval metrics — Section 12.1:

  "Recall@K — whether relevant evidence appears in the retrieved set.
  MRR@K — how high the first relevant result appears. Precision@K where
  useful. Chunk-strategy comparison to justify the final indexing design."

Standard IR metrics, computed against a `BenchmarkQuery`'s
`relevant_chunk_ids` (Phase 2's `is_selected_passage` ground truth,
assembled by `query_set.py`). Deliberately generic over "what produced
this ranked list" — `evaluate_retrieval()` takes a plain ranked list of
chunk_ids, so the exact same function scores dense-only, BM25-only,
hybrid, or hybrid+reranked results identically, which is what Section
12.3's ablation table needs (one scoring function, several retrieval
configurations run through it, not a different metric implementation per
configuration).

A query with `relevant_chunk_ids == []` (this sandbox's
"unsupported_adversarial" category, `query_set.py`) is excluded from
Recall@K/MRR@K/Precision@K averages by `aggregate_retrieval_metrics()` —
scoring "did retrieval find the relevant passage" against a query that
was deliberately constructed to have no relevant passage would be
meaningless (Recall@K is trivially 0 by definition for every such query,
and averaging that in would just dilute the real retrieval-quality signal
with a constant). Those queries are still exercised end-to-end by the
generation-metrics module (`generation_metrics.py`) — for them, the
question isn't "did retrieval find the right passage" but "did the
system correctly refuse," a different, correctly-separated metric.
"""
from __future__ import annotations

from pydantic import BaseModel


class RetrievalScore(BaseModel):
    query_id: str
    recall_at_k: float  # 1.0 if any relevant_chunk_id appears in the top-K, else 0.0
    mrr_at_k: float  # 1 / rank of the first relevant chunk_id in the top-K (0.0 if none found)
    precision_at_k: float  # (# relevant chunk_ids in top-K) / K


def score_single_query(ranked_chunk_ids: list[str], relevant_chunk_ids: list[str], k: int) -> tuple[float, float, float]:
    """Returns (recall_at_k, mrr_at_k, precision_at_k) for one query.
    Caller (evaluate_retrieval) is responsible for skipping queries with
    no relevant_chunk_ids — see module docstring for why."""
    top_k = ranked_chunk_ids[:k]
    relevant_set = set(relevant_chunk_ids)

    hits_in_top_k = [cid for cid in top_k if cid in relevant_set]
    recall = 1.0 if hits_in_top_k else 0.0
    precision = len(hits_in_top_k) / k if k > 0 else 0.0

    mrr = 0.0
    for rank, cid in enumerate(top_k, start=1):
        if cid in relevant_set:
            mrr = 1.0 / rank
            break

    return recall, mrr, precision


def evaluate_retrieval(
    query_id: str, ranked_chunk_ids: list[str], relevant_chunk_ids: list[str], k: int
) -> RetrievalScore | None:
    """Returns None (not a zero score) for a query with no relevant_chunk_ids
    — see module docstring; None is the caller's signal to exclude it from
    aggregation entirely, rather than a real 0.0 the caller might
    accidentally average in."""
    if not relevant_chunk_ids:
        return None
    recall, mrr, precision = score_single_query(ranked_chunk_ids, relevant_chunk_ids, k)
    return RetrievalScore(query_id=query_id, recall_at_k=recall, mrr_at_k=mrr, precision_at_k=precision)


class AggregateRetrievalMetrics(BaseModel):
    k: int
    num_scored_queries: int  # excludes adversarial/no-ground-truth queries — see module docstring
    mean_recall_at_k: float
    mean_mrr_at_k: float
    mean_precision_at_k: float


def aggregate_retrieval_metrics(scores: list[RetrievalScore], k: int) -> AggregateRetrievalMetrics:
    if not scores:
        raise ValueError("Cannot aggregate retrieval metrics from an empty score list — no queries had ground truth to score against.")
    n = len(scores)
    return AggregateRetrievalMetrics(
        k=k,
        num_scored_queries=n,
        mean_recall_at_k=round(sum(s.recall_at_k for s in scores) / n, 4),
        mean_mrr_at_k=round(sum(s.mrr_at_k for s in scores) / n, 4),
        mean_precision_at_k=round(sum(s.precision_at_k for s in scores) / n, 4),
    )
