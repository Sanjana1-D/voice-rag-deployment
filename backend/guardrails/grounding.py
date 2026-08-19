"""
Ungrounded-answer guardrail — Section 10 table, row 5, and Section 10.1:

  | Ungrounded answer | Evidence/claim | Regenerate or refuse |
  |                    | verification    |                       |
  |                    | fails           |                       |

  RETRIEVED EVIDENCE -> ANSWER GENERATION -> CLAIM / EVIDENCE CHECK
                                              -> PASS -> ANSWER
                                              -> FAIL -> REGENERATE / REFUSE

This is explicitly the layer that `schema.py`'s (Phase 7) own docstring
calls out as *not* covered there: "This is deliberately narrower than
Section 10's guardrails: it is a structural sanity check on the
generator's own output [...] not a claim/evidence semantic verification
(that independent check is Section 10.1's verify_grounding() stage)."
Phase 7's `GeneratedAnswer` validators only check that cited chunk_ids
were actually offered as evidence and that a self-reported "should_answer"
comes with non-empty answer/sources — they trust the model's own
`grounded` self-report at face value. This module is the independent
check that doesn't trust it: it re-derives a grounding signal from the
actual answer text against the actual cited evidence text, so a generator
(especially a real LLM one) that *claims* `grounded=true` but wrote
something the cited passages don't actually support gets caught.

Same real/offline-dev pattern as embeddings/reranker, and reuses the exact
same Unicode-category-aware, Devanagari-bug-fixed bag-of-words cosine
already built for Strategy A chunking (Phase 2) and LexicalOverlapReranker
(Phase 6) — deliberately not a third reimplementation of text similarity
in this codebase:

  - LexicalOverlapGroundingVerifier: dependency-free, offline, real
    default. Compares the generated answer text against the concatenated
    text of its cited source chunks via bag-of-words cosine similarity.
    This is a genuine (if coarse) grounding signal — an answer that shares
    little vocabulary with what it claims to cite is a real red flag — but
    it is NOT a claim-level entailment check: it cannot detect a fluent
    answer that reuses the cited passage's vocabulary while still
    asserting something the passage doesn't say (a real LLM-as-judge
    entailment checker would). Tagged accordingly; the module docstring
    says so rather than overclaiming.

Section 10.1's NOTE applies here too, restated (not just cross-referenced)
because it's the second guardrail module in this package where it's the
single most important caveat: "Thresholds for retrieval confidence and
grounding should be calibrated empirically on a validation set rather than
chosen arbitrarily." `min_similarity` below is exactly such a placeholder.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from backend.chunking.similarity import bag_of_words_cosine_similarity
from backend.generation.schema import GeneratedAnswer
from backend.guardrails.schema import GuardrailAction, GuardrailStage, GuardrailVerdict
from backend.retrieval.hybrid_retriever import ScoredChunk

DEFAULT_MIN_GROUNDING_SIMILARITY = 0.05


class GroundingVerifier(ABC):
    name: str

    @abstractmethod
    def score(self, answer_text: str, cited_evidence_text: str) -> float:
        """Higher = more textually consistent with the cited evidence."""
        raise NotImplementedError


class LexicalOverlapGroundingVerifier(GroundingVerifier):
    """See module docstring for what this does and does NOT catch relative
    to a real entailment/claim-check model."""

    def __init__(self) -> None:
        self.name = "lexical_overlap_grounding_dev"

    def score(self, answer_text: str, cited_evidence_text: str) -> float:
        return bag_of_words_cosine_similarity(answer_text, cited_evidence_text)


def get_grounding_verifier(name: str = "lexical_overlap_grounding_dev", **kwargs) -> GroundingVerifier:
    if name == "lexical_overlap_grounding_dev":
        return LexicalOverlapGroundingVerifier(**kwargs)
    raise ValueError(f"Unknown grounding verifier: {name!r}")


def verify_grounding(
    verifier: GroundingVerifier,
    answer: GeneratedAnswer,
    evidence: list[ScoredChunk],
    *,
    min_similarity: float = DEFAULT_MIN_GROUNDING_SIMILARITY,
) -> GuardrailVerdict:
    """Section 10.1's CLAIM / EVIDENCE CHECK stage. Runs after Phase 7's
    generate_grounded_answer(), using its output plus the same evidence
    list that was given to the generator.

    If the generator itself already said should_answer=False (it refused,
    or the empty-evidence short-circuit in generate_grounded_answer()
    fired), there is no claim to verify — this passes trivially rather
    than penalizing a refusal for having no cited text to compare against.
    Verification only meaningfully applies when the generator claims it
    answered from grounded evidence.
    """
    if not answer.should_answer:
        return GuardrailVerdict(
            stage=GuardrailStage.UNGROUNDED_ANSWER,
            check_name=verifier.name,
            passed=True,
            action=GuardrailAction.ALLOW,
            reason="Generator did not claim to answer (should_answer=False) — nothing to verify.",
            details={"should_answer": False},
        )

    cited_chunks = {sc.chunk.metadata.chunk_id: sc.chunk.text for sc in evidence}
    cited_texts = [cited_chunks[cid] for cid in answer.sources if cid in cited_chunks]
    # answer.sources being a genuine subset of evidence_chunk_ids is already
    # enforced by GeneratedAnswer's own validator (Phase 7, schema.py) — the
    # `if cid in cited_chunks` guard above is defense in depth, not the
    # primary check, so a lookup miss can never raise here.
    cited_evidence_text = " ".join(cited_texts)

    if not cited_evidence_text.strip():
        # should_answer=True but no cited text resolved — schema.py's own
        # validator (Phase 7) already requires non-empty `sources` when
        # should_answer=True, so reaching this branch means every cited id
        # failed to resolve against the evidence list passed in here (a
        # caller/plumbing bug, e.g. verifying against the wrong evidence
        # list) rather than a normal generator behavior — surfaced as a
        # guardrail failure rather than silently passing or crashing.
        return GuardrailVerdict(
            stage=GuardrailStage.UNGROUNDED_ANSWER,
            check_name=verifier.name,
            passed=False,
            action=GuardrailAction.REFUSE,
            reason="should_answer=True but none of the cited source chunk_ids resolved against the supplied evidence list.",
            details={"sources": answer.sources, "evidence_chunk_ids": [sc.chunk.metadata.chunk_id for sc in evidence]},
        )

    similarity = verifier.score(answer.answer, cited_evidence_text)
    if similarity < min_similarity:
        return GuardrailVerdict(
            stage=GuardrailStage.UNGROUNDED_ANSWER,
            check_name=verifier.name,
            passed=False,
            action=GuardrailAction.REGENERATE,
            reason=(
                f"Grounding similarity {similarity:.4f} between the answer and its cited evidence "
                f"is below the minimum threshold {min_similarity:.4f} — the model's grounded=True "
                "self-report is not independently supported."
            ),
            details={"similarity": similarity, "min_similarity": min_similarity, "num_cited": len(cited_texts)},
        )

    return GuardrailVerdict(
        stage=GuardrailStage.UNGROUNDED_ANSWER,
        check_name=verifier.name,
        passed=True,
        action=GuardrailAction.ALLOW,
        reason=f"Grounding similarity {similarity:.4f} meets the minimum threshold {min_similarity:.4f}.",
        details={"similarity": similarity, "min_similarity": min_similarity, "num_cited": len(cited_texts)},
    )
