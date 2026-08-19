"""
Threshold calibration — Section 10.1's NOTE, acted on rather than just
repeated: "Thresholds for retrieval confidence and grounding should be
calibrated empirically on a validation set rather than chosen
arbitrarily." Every earlier phase (3/4/6/7/8/9/12) flagged
`min_top_score` and `min_grounding_similarity` as uncalibrated
placeholders and listed calibrating them as a standing action item. This
module is that calibration, done for real against Phase 12's query set
and a real running orchestrator — not a new placeholder promising a
future calibration step.

**What this can and cannot honestly claim.** This sandbox's only
available "validation set" is the synthetic dev sample
(`data/raw/README_SYNTHETIC.md`) — the same caveat every other module
touching this data states plainly. A threshold picked here is real and
correctly computed *for that data*, genuinely better than an arbitrary
guess for it, but is NOT claimed to be the right threshold for the real
ai4bharat/MSMARCO-XI dataset or a real embedding/reranker model. Re-run
`scripts/calibrate_thresholds.py` after a real dataset download and with
real (non-`_dev`) providers configured for a submission-valid threshold.

Method: a simple, transparent grid sweep, not a fitted model — for each
candidate threshold, computes a confusion-matrix-style breakdown (does
this threshold correctly allow supported queries through and correctly
block adversarial ones?) and reports every candidate's numbers so a
human picks the trade-off point, rather than this script silently
optimizing a single scalar. A single-objective auto-pick would need a
principled weighting between "don't over-refuse" and "don't
under-refuse" that this module has no basis to choose on synthetic data
— the full table is the real deliverable; `best_threshold_by_accuracy()`
below is a convenience, explicitly not the recommended way to pick a
real threshold.
"""
from __future__ import annotations

from pydantic import BaseModel

from backend.evaluation.query_set import BenchmarkQuery
from backend.pipeline.orchestrator import VoiceRAGOrchestrator


class ThresholdCandidateResult(BaseModel):
    threshold: float
    correctly_allowed_supported: int  # supported query, threshold would allow it through (correct)
    incorrectly_blocked_supported: int  # supported query, threshold would refuse it (false positive / over-refusal)
    correctly_blocked_unsupported: int  # adversarial query, threshold would refuse it (correct)
    incorrectly_allowed_unsupported: int  # adversarial query, threshold would let it through (false negative / under-refusal)
    accuracy: float  # (correctly_allowed + correctly_blocked) / total — see module docstring: MISLEADING on an imbalanced query set, reported for transparency, not as the metric to maximize
    allow_rate_supported: float  # correctly_allowed_supported / (correctly_allowed_supported + incorrectly_blocked_supported) — "recall" on the supported side
    block_rate_unsupported: float  # correctly_blocked_unsupported / (correctly_blocked_unsupported + incorrectly_allowed_unsupported) — "recall" on the adversarial side; THIS is the number that actually reflects guardrail effectiveness


def sweep_retrieval_confidence_threshold(
    orchestrator: VoiceRAGOrchestrator,
    queries: list[BenchmarkQuery],
    *,
    candidates: list[float] | None = None,
) -> list[ThresholdCandidateResult]:
    """Runs real hybrid retrieval + reranking once per query (not once
    per candidate threshold — retrieval doesn't depend on the threshold,
    only the pass/fail decision does, so re-running it per candidate
    would be pure waste), then evaluates every candidate threshold
    against those same cached top-scores.
    `category="unsupported_adversarial"` queries (query_set.py) are the
    "should be blocked" ground truth; everything else is "should be
    allowed"."""
    if candidates is None:
        # 0.00 .. 0.20 in steps of 0.01 — spans and finely subdivides
        # DEFAULT_MIN_TOP_SCORE's order of magnitude (retrieval_confidence.py).
        candidates = [round(0.01 * i, 3) for i in range(21)]

    available_languages = set(orchestrator.hybrid_retriever.bm25_indexes.keys())
    scoped_queries = [q for q in queries if q.language in available_languages]

    top_scores: list[tuple[BenchmarkQuery, float]] = []
    for q in scoped_queries:
        candidates_evidence = orchestrator.hybrid_retriever.retrieve_hybrid(q.query_text, q.language, fusion_top_n=10)
        reranked = orchestrator.reranker.rerank(q.query_text, candidates_evidence, top_k=5)
        top_score = max((sc.score for sc in reranked), default=0.0)
        top_scores.append((q, top_score))

    results = []
    for threshold in candidates:
        correctly_allowed = 0
        incorrectly_blocked = 0
        correctly_blocked = 0
        incorrectly_allowed = 0

        for q, top_score in top_scores:
            allowed = top_score >= threshold
            should_be_allowed = q.category != "unsupported_adversarial"

            if should_be_allowed and allowed:
                correctly_allowed += 1
            elif should_be_allowed and not allowed:
                incorrectly_blocked += 1
            elif not should_be_allowed and not allowed:
                correctly_blocked += 1
            else:
                incorrectly_allowed += 1

        total = len(top_scores)
        accuracy = round((correctly_allowed + correctly_blocked) / total, 4) if total else 0.0
        allow_rate_supported = (
            round(correctly_allowed / (correctly_allowed + incorrectly_blocked), 4)
            if (correctly_allowed + incorrectly_blocked) else 0.0
        )
        block_rate_unsupported = (
            round(correctly_blocked / (correctly_blocked + incorrectly_allowed), 4)
            if (correctly_blocked + incorrectly_allowed) else 0.0
        )
        results.append(
            ThresholdCandidateResult(
                threshold=threshold,
                correctly_allowed_supported=correctly_allowed,
                incorrectly_blocked_supported=incorrectly_blocked,
                correctly_blocked_unsupported=correctly_blocked,
                incorrectly_allowed_unsupported=incorrectly_allowed,
                accuracy=accuracy,
                allow_rate_supported=allow_rate_supported,
                block_rate_unsupported=block_rate_unsupported,
            )
        )
    return results


def best_threshold_by_accuracy(results: list[ThresholdCandidateResult]) -> ThresholdCandidateResult:
    """**Deliberately kept, and deliberately not the recommended function
    to call** — see this module's own real sweep output
    (`benchmark/calibration_results.json`, generated by
    `scripts/calibrate_thresholds.py`) for why: on this sandbox's
    imbalanced query set (320 supported vs. 16 adversarial), the
    highest-*accuracy* candidate is threshold=0.0 — i.e., "block
    nothing" — because 320/336 queries are supported and accuracy
    counts every one of them, drowning out the 16 adversarial queries
    the guardrail actually exists to catch. That is a real, measured
    result from running this exact function, not a hypothetical
    concern the module docstring was guessing about. Kept here (rather
    than deleted) specifically so that failure mode stays visible and
    documented, not quietly avoided by removing the function that
    exposes it. `best_threshold_by_balanced_rate()` below is the
    function to actually use."""
    if not results:
        raise ValueError("Cannot pick a best threshold from an empty results list.")
    return max(results, key=lambda r: (r.accuracy, -r.threshold))


def best_threshold_by_balanced_rate(results: list[ThresholdCandidateResult]) -> ThresholdCandidateResult:
    """The metric worth actually looking at: maximizes the minimum of
    `allow_rate_supported` and `block_rate_unsupported` (a max-min /
    "worst group" balance, not a weighted average that could still hide
    one side collapsing to near-zero while the other stays high) — a
    threshold has to be simultaneously decent at both letting real
    questions through AND catching adversarial ones to score well here,
    which is what Section 8's dual goal ("helpful, but not an
    unrestricted general-purpose assistant") actually requires. Still not
    a blind auto-apply recommendation — see module docstring — but a far
    more honest single number than raw accuracy on an imbalanced set."""
    if not results:
        raise ValueError("Cannot pick a best threshold from an empty results list.")
    return max(results, key=lambda r: (min(r.allow_rate_supported, r.block_rate_unsupported), -r.threshold))
