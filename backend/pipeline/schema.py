"""
Orchestration harness contracts — Section 13.

Section 13.1's reliability checklist requires "structured logs with
request ID", "per-stage timing", and "final response schema validation" —
this module is the schema half of all three: `StageTimings` mirrors
Section 11.1's instrumentation list field-for-field, and
`PipelineResponse` is the "final structured response" Section 4.1's
`return_structured_response()` produces, validated the same way Phase 7's
`GeneratedAnswer` and Phase 8's `GuardrailVerdict` are — a pydantic model
with real invariants, not a loose dict.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator

from backend.guardrails.schema import GuardrailVerdict


class PipelineStatus(str, Enum):
    """What return_structured_response() ultimately reports. Distinct from
    GuardrailAction (Phase 8): a GuardrailAction is what one check
    recommends; PipelineStatus is what the orchestrator actually did as a
    result of the full run."""

    SUCCESS = "success"  # generated an answer, all guardrails passed
    REFUSED = "refused"  # a guardrail correctly declined to answer (off-topic, low confidence, unsafe, injection, ungrounded-after-retry)
    REJECTED_INPUT = "rejected_input"  # Section 10 row 7: malformed request, never entered the pipeline proper
    ERROR = "error"  # a service failure exhausted retries with no fallback (Section 10 row 6)


class StageTimings(BaseModel):
    """Section 11.1's instrumentation list, field-for-field. Every field is
    Optional because not every request exercises every stage (a text
    query has no stt_ms; a request that fails validate_input never
    reaches retrieval; a refused-for-low-confidence request never reaches
    generation/grounding) — Section 11.3's benchmark method already
    expects "unsupported queries" in the representative query set, and
    those legitimately have a shorter, real stage list, not a full one
    padded with zeros.

    embedding_ms is populated as of Phase 13: HybridRetriever.retrieve_dense()
    (Phase 5) originally coupled query-embedding computation with the
    Qdrant search call in one method, so it couldn't be measured
    independently of dense_retrieval_ms without either changing
    HybridRetriever's public API or embedding the query twice just to
    measure it (wasteful, and would double-count real cost against a real
    embedding model). Phase 13 did the former: HybridRetriever now exposes
    embed_query() + search_by_vector() as separately-timeable primitives
    (see backend/retrieval/hybrid_retriever.py), and the orchestrator's
    retrieve_dense() stage method calls them separately instead of the
    combined retrieve_dense() wrapper every earlier phase's code still
    uses unchanged. dense_retrieval_ms below is now the Qdrant search call
    alone, not search+embedding combined as it was through Phase 12 — a
    real, if small, change to what that field measures; anyone comparing
    dense_retrieval_ms numbers from a Phase 9-12 benchmark run against a
    Phase 13+ one should account for embedding_ms having moved out of it.
    """

    stt_ms: float | None = None
    query_processing_ms: float | None = None  # validate_input + detect_language + classify_query combined (Section 13.2's "Language + intent routing")
    embedding_ms: float | None = None  # populated as of Phase 13 — see note above
    dense_retrieval_ms: float | None = None
    bm25_ms: float | None = None
    fusion_ms: float | None = None
    rerank_ms: float | None = None
    generation_ms: float | None = None
    grounding_ms: float | None = None
    total_rag_ms: float | None = None  # retrieval through grounding verification, text-query entrypoint's scope
    total_voice_to_answer_ms: float | None = None  # stt_ms + total_rag_ms, voice-query entrypoint only

    # Added for Section 15.4's technical panel: "Retrieval count and
    # reranking count." Counts, not timings, but kept on StageTimings
    # rather than a new model — they're populated at exactly the same two
    # call sites (fuse_results()/rerank() in orchestrator.py's _run()) as
    # fusion_ms/rerank_ms, so a caller wanting "how many candidates flowed
    # through this request" gets it alongside the timing for the stage
    # that produced it. None (not 0) for any request that never reached
    # retrieval — a refused-before-retrieval or rejected-input response
    # genuinely has no candidate count, not a count of zero; the frontend
    # (apps/web/components/LatencyPanel.tsx) renders these separately
    # from the ms-suffixed fields for exactly that reason — a 0-candidate
    # result and a never-reached-retrieval result must stay visually
    # distinguishable, not both collapse to blank/omitted.
    retrieved_candidate_count: int | None = None  # len(candidates) after RRF fusion, before reranking
    reranked_candidate_count: int | None = None  # len(evidence) after reranking


class SourceCitation(BaseModel):
    """One cited evidence passage — Section 15.3: "show top supporting
    passages ... show title/source metadata when available ... show a
    chunk identifier for traceability." Added alongside (not replacing)
    `PipelineResponse.sources: list[str]` below: that field is Phase 7's
    `GeneratedAnswer.sources` contract (chunk_ids only), already asserted
    against as `list[str]` by many existing Phase 7-11 tests — changing
    its type would be a breaking change for no real gain. This is
    additive: the fuller Section 15.3 detail, built by the orchestrator
    from the same `evidence` list it already has in scope when `sources`
    is set, not a second retrieval.
    """

    chunk_id: str
    text: str
    language: str
    chunk_strategy: str

    # Section 15.3 says "when available" — MSMARCO-XI has neither
    # title nor url at the passage level (see docs/DATASET_SCHEMA.md,
    # Phase 1's real finding, not an assumption), so both stay None here
    # rather than fabricated. Kept for schema forward-compatibility with
    # a corpus that does have them.
    title: str | None = None
    url: str | None = None


class PipelineResponse(BaseModel):
    request_id: str
    status: PipelineStatus
    language: str  # resolved language: detect_language()'s output, not necessarily the request's original hint

    # Populated on SUCCESS; None/empty otherwise. Mirrors Phase 7's
    # GeneratedAnswer fields directly rather than re-deriving them, so a
    # caller doesn't need to reach into a nested object for the common
    # case — see `generated_answer` below for the full underlying object
    # when it exists (e.g. for logging/debugging/eval).
    answer: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    grounded: bool | None = None
    sources: list[str] = Field(default_factory=list)
    source_citations: list[SourceCitation] = Field(default_factory=list)  # see SourceCitation docstring above

    transcript: str | None = None  # voice queries only: what transcribe() produced, shown per Section 8.2 "Transcribed text appears"
    query_type: str | None = None  # classify_query()'s heuristic guess (Section 12.1's real query_type categories)

    stage_timings: StageTimings = Field(default_factory=StageTimings)
    guardrail_verdicts: list[GuardrailVerdict] = Field(default_factory=list)  # every verdict that ran, in order — full traceability per Section 26

    error_message: str | None = None  # populated on ERROR/REJECTED_INPUT

    @model_validator(mode="after")
    def _success_implies_answer_content(self) -> "PipelineResponse":
        if self.status == PipelineStatus.SUCCESS and not (self.answer and self.answer.strip()):
            raise ValueError("status=SUCCESS but answer is empty — a successful response must contain an answer.")
        return self

    @model_validator(mode="after")
    def _error_states_have_a_message(self) -> "PipelineResponse":
        if self.status in (PipelineStatus.ERROR, PipelineStatus.REJECTED_INPUT) and not self.error_message:
            raise ValueError(f"status={self.status.value} requires a non-empty error_message.")
        return self
