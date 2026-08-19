"""
Reciprocal Rank Fusion (Section 7.3).

"The initial plan is Reciprocal Rank Fusion (RRF), because it combines
ranking signals without requiring the dense and sparse systems to have
directly comparable score scales." — which is the actual reason RRF and
not a weighted-score blend: BM25 scores and cosine similarities live on
totally different scales (BM25 is unbounded, cosine is [-1, 1]), and RRF
sidesteps that by fusing on *rank position* instead of raw score.

score(doc) = sum over lists L containing doc of  weight(L) / (k + rank_in_L(doc))

rank is 1-indexed (the top result in a list has rank 1). A document that
doesn't appear in a list contributes 0 from that list — it isn't penalized
beyond simply not getting that list's contribution.
"""
from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """
    ranked_lists: e.g. [dense_ranked_chunk_ids, bm25_ranked_chunk_ids] —
    each already sorted best-first, containing chunk_ids (or any hashable
    document id).
    k: RRF's damping constant. 60 is the standard default from the
       original RRF paper and TREC usage; larger k flattens the influence
       of rank differences further down each list.
    weights: optional per-list weight (default: 1.0 for every list) — lets
       a future ablation (Section 12.3: "weighted score fusion" variants)
       favor one retrieval signal over the other without changing the
       fusion algorithm itself.

    Returns (doc_id, fused_score) sorted by fused_score descending. Ties
    are broken by first-list, then-rank order for determinism (Python's
    sort is stable, and we iterate lists/ranks in a fixed order).
    """
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError(f"weights length ({len(weights)}) must match ranked_lists length ({len(ranked_lists)})")
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores: dict[str, float] = defaultdict(float)
    first_seen_order: dict[str, int] = {}
    counter = 0

    for list_weight, ranked_list in zip(weights, ranked_lists):
        for rank, doc_id in enumerate(ranked_list, start=1):
            scores[doc_id] += list_weight / (k + rank)
            if doc_id not in first_seen_order:
                first_seen_order[doc_id] = counter
                counter += 1

    fused = sorted(scores.items(), key=lambda item: (-item[1], first_seen_order[item[0]]))
    return fused
