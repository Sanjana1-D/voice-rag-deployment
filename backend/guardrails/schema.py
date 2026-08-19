"""
Guardrail contract — Section 10.

Section 10's table lists seven guardrails (off-topic, low retrieval
confidence, prompt injection, unsafe/inappropriate content, ungrounded
answer, service failure, invalid input), each with a **Detection** and an
**Action** column. This module is the structured contract every individual
guardrail check in this package returns, so that:

  - Phase 9's orchestrator can inspect *why* a guardrail fired (`reason`,
    `details`) rather than getting a bare boolean, per Section 26's
    "make every answer traceable" principle applied to refusals too — a
    refusal should be exactly as explainable as an answer.
  - every check across this package (retrieval-confidence, prompt-injection,
    safety, grounding, resilience, input-validation) reports through one
    shared shape, so Phase 9 doesn't need seven different ad-hoc return
    types to wire together.

Same real/offline-dev tagging discipline as Phase 3/6/7 (`EmbeddingProvider
.name` / `Reranker.name` / `AnswerGenerator.name`): every concrete check
below sets a `check_name` so a verdict can always be traced to exactly
which implementation produced it (e.g. a rule-based safety filter vs. a
future ML classifier), not just "safety guardrail fired" with no further
detail.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class GuardrailStage(str, Enum):
    """Mirrors Section 10's table rows exactly, so a verdict's `stage`
    always matches back to a named row in the spec."""

    OFF_TOPIC = "off_topic"
    LOW_RETRIEVAL_CONFIDENCE = "low_retrieval_confidence"
    PROMPT_INJECTION = "prompt_injection"
    UNSAFE_CONTENT = "unsafe_content"
    UNGROUNDED_ANSWER = "ungrounded_answer"
    SERVICE_FAILURE = "service_failure"
    INVALID_INPUT = "invalid_input"


class GuardrailAction(str, Enum):
    """Section 10's "Action" column, normalized to a fixed vocabulary so
    Phase 9's orchestrator can switch on it instead of parsing free text."""

    ALLOW = "allow"
    REFUSE = "refuse"
    REGENERATE = "regenerate"
    RETRY = "retry"
    FALLBACK = "fallback"
    REJECT_REQUEST = "reject_request"  # invalid input: return a structured validation error, no pipeline run


class GuardrailVerdict(BaseModel):
    stage: GuardrailStage
    check_name: str  # provenance, e.g. "retrieval_confidence_threshold", "pattern_injection_detector_v1"
    passed: bool  # True = no problem detected, pipeline may continue
    action: GuardrailAction
    reason: str  # human-readable explanation, always populated (even when passed=True, e.g. "score 0.41 >= threshold 0.05")
    details: dict = Field(default_factory=dict)  # structured evidence for the verdict: scores, matched patterns, etc.

    @property
    def blocks_pipeline(self) -> bool:
        """Convenience for Phase 9: does this verdict mean "stop and act
        on `action`" rather than "continue to the next stage"?"""
        return not self.passed
