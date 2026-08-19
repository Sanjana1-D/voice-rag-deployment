"""
Guardrail pipeline composition — Section 10 end to end.

Same deliberate scoping as Phase 6's `retrieve_top_evidence` and Phase 7's
`generate_grounded_answer`: this is the *minimal* composition needed to
exercise every guardrail in this package together against real
Phase 5/6/7 objects, not the full Phase 9 orchestration harness (no
per-stage timeouts, no service-failure retry wiring here — that's
`resilience.py`'s job to provide as a primitive and Phase 9's job to wire
in). What belongs here: the fixed *order and composition* of Section 10's
guardrail rows relative to the generate step, since that ordering is a
guardrail-design decision, not an orchestration-plumbing one.

Two entrypoints, matching Section 10.1's diagram
(EVIDENCE -> GENERATION -> CLAIM/EVIDENCE CHECK):

  - `apply_pre_generation_guardrails()` — everything that can and should
    be checked *before* paying for a (possibly billed, real-LLM) generate
    call: unsafe query content, prompt injection in the query, retrieval
    confidence (off-topic/low-confidence rows), and prompt injection
    lurking in the evidence text itself.
  - `apply_post_generation_guardrails()` — everything that can only be
    checked *after* generation exists: unsafe content in the generated
    answer, and grounding verification against the cited evidence.

Both run every check in their group and return the full list of verdicts
(not just the first failure) — Section 26's "make every answer traceable"
principle applied to the guardrail layer itself: a caller inspecting a
refusal should be able to see every check that ran and why each one
passed or failed, not just whichever one happened to fire first.
`first_blocking_verdict()` is the convenience for the common case of
"just tell me whether to stop and what to do."
"""
from __future__ import annotations

from backend.generation.schema import GeneratedAnswer
from backend.guardrails.grounding import GroundingVerifier, verify_grounding
from backend.guardrails.prompt_injection import PromptInjectionDetector
from backend.guardrails.retrieval_confidence import check_retrieval_confidence
from backend.guardrails.safety import SafetyClassifier, check_unsafe_content
from backend.guardrails.schema import GuardrailVerdict
from backend.retrieval.hybrid_retriever import ScoredChunk


def first_blocking_verdict(verdicts: list[GuardrailVerdict]) -> GuardrailVerdict | None:
    """First verdict with passed=False, in the order the list was built —
    for pipeline control flow that only needs "should I stop, and how".
    Returns None if every verdict in the list passed."""
    for verdict in verdicts:
        if not verdict.passed:
            return verdict
    return None


def apply_pre_generation_guardrails(
    query: str,
    evidence: list[ScoredChunk],
    *,
    injection_detector: PromptInjectionDetector,
    safety_classifier: SafetyClassifier,
    min_top_score: float | None = None,
) -> list[GuardrailVerdict]:
    """Run before calling an AnswerGenerator. Order:
      1. Unsafe content in the query — cheapest check, and no point
         checking anything else about a request that should be refused
         outright regardless of what the corpus contains.
      2. Prompt injection in the query.
      3. Retrieval confidence (off-topic / low-confidence rows) — requires
         `evidence`, i.e. this must run after Phase 6's retrieval, not
         before.
      4. Prompt injection scan across every evidence chunk's text (the
         indirect-injection surface — see prompt_injection.py's module
         docstring). Only reached if evidence exists and cleared the
         confidence check, since there's no point scanning evidence that's
         about to be refused anyway.
    """
    verdicts: list[GuardrailVerdict] = []

    verdicts.append(check_unsafe_content(safety_classifier, query, source="query"))
    verdicts.append(injection_detector.scan(query, source="query"))

    confidence_kwargs = {} if min_top_score is None else {"min_top_score": min_top_score}
    confidence_verdict = check_retrieval_confidence(evidence, **confidence_kwargs)
    verdicts.append(confidence_verdict)

    if confidence_verdict.passed:
        for sc in evidence:
            verdicts.append(
                injection_detector.scan(sc.chunk.text, source=f"evidence:{sc.chunk.metadata.chunk_id}")
            )

    return verdicts


def apply_post_generation_guardrails(
    answer: GeneratedAnswer,
    evidence: list[ScoredChunk],
    *,
    safety_classifier: SafetyClassifier,
    grounding_verifier: GroundingVerifier,
    min_grounding_similarity: float | None = None,
) -> list[GuardrailVerdict]:
    """Run after an AnswerGenerator produces a GeneratedAnswer. Order:
      1. Unsafe content in the generated answer text — checked even for a
         should_answer=False refusal, since a generator (especially a
         real LLM one) could in principle write something unsafe in its
         *refusal explanation* text too.
      2. Grounding verification (Section 10.1) — the independent
         claim/evidence check `verify_grounding()` already short-circuits
         to passed=True when should_answer=False (see grounding.py), so
         it's always safe to include here regardless of whether the
         generator answered or refused.
    """
    verdicts: list[GuardrailVerdict] = []

    verdicts.append(check_unsafe_content(safety_classifier, answer.answer, source="generated_answer"))

    grounding_kwargs = {} if min_grounding_similarity is None else {"min_similarity": min_grounding_similarity}
    verdicts.append(verify_grounding(grounding_verifier, answer, evidence, **grounding_kwargs))

    return verdicts
