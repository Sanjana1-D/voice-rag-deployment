"""
Off-topic and low-retrieval-confidence guardrails — Section 10 table, rows
1 and 2:

  | Off-topic            | Query not supported by corpus/retrieval | Refuse with transparent explanation |
  | Low retrieval        | Weak top scores / insufficient evidence | Do not generate unsupported answer  |
  | confidence           |                                          |                                      |

These two rows are collapsed into one check here, deliberately: both are
detected the same way (the strength of Phase 6's reranked evidence scores)
and both take the same action (refuse before ever calling the generator).
The spec doesn't require them to be separate code paths, only separate
*rows in the guardrail table describing distinct failure modes* — "the
query has nothing to do with this corpus" and "the corpus might cover this
but retrieval came back weak" are different situations, so `check_name`
and `reason` distinguish them (empty evidence -> off_topic-flavored reason;
non-empty but weak evidence -> low_confidence-flavored reason) even though
one function and one threshold handle both.

Section 10.1's NOTE applies directly here: "Thresholds for retrieval
confidence and grounding should be calibrated empirically on a validation
set rather than chosen arbitrarily." The default threshold below is a
placeholder for exactly the same reason ExtractiveTemplateGenerator's
`should_answer_threshold` (Phase 7) was: it makes the refuse-path
reachable and testable, not tuned. Same caveat, restated here so it isn't
lost: calibrate on a real validation set before trusting this number.
"""
from __future__ import annotations

from backend.guardrails.schema import GuardrailAction, GuardrailStage, GuardrailVerdict
from backend.retrieval.hybrid_retriever import ScoredChunk

DEFAULT_MIN_TOP_SCORE = 0.05


def check_retrieval_confidence(
    evidence: list[ScoredChunk],
    *,
    min_top_score: float = DEFAULT_MIN_TOP_SCORE,
) -> GuardrailVerdict:
    """Runs after Phase 6's `retrieve_top_evidence`, before Phase 7's
    `generate_grounded_answer` is ever called — the whole point is to avoid
    an unsupported (or, for a real LLM generator, needlessly billed) call
    when there's nothing worth answering from.

    Empty evidence (nothing retrieved at all) and non-empty-but-weak
    evidence are both `passed=False`, same action (REFUSE); only the
    `check_name`/`reason` differ, so a caller inspecting the verdict can
    still tell "the corpus has nothing on this topic" apart from "the
    corpus might have something, but retrieval wasn't confident."
    """
    if not evidence:
        return GuardrailVerdict(
            stage=GuardrailStage.OFF_TOPIC,
            check_name="empty_evidence",
            passed=False,
            action=GuardrailAction.REFUSE,
            reason="No evidence was retrieved for this query — it is likely not covered by the corpus.",
            details={"top_score": None, "min_top_score": min_top_score, "num_evidence": 0},
        )

    top_score = max(sc.score for sc in evidence)
    if top_score < min_top_score:
        return GuardrailVerdict(
            stage=GuardrailStage.LOW_RETRIEVAL_CONFIDENCE,
            check_name="retrieval_confidence_threshold",
            passed=False,
            action=GuardrailAction.REFUSE,
            reason=(
                f"Top retrieval score {top_score:.4f} is below the minimum confidence "
                f"threshold {min_top_score:.4f} — evidence is too weak to support an answer."
            ),
            details={"top_score": top_score, "min_top_score": min_top_score, "num_evidence": len(evidence)},
        )

    return GuardrailVerdict(
        stage=GuardrailStage.LOW_RETRIEVAL_CONFIDENCE,
        check_name="retrieval_confidence_threshold",
        passed=True,
        action=GuardrailAction.ALLOW,
        reason=f"Top retrieval score {top_score:.4f} meets the minimum confidence threshold {min_top_score:.4f}.",
        details={"top_score": top_score, "min_top_score": min_top_score, "num_evidence": len(evidence)},
    )
