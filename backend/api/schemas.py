"""
HTTP-facing request/response schemas for backend/api/ (Section 14).

Deliberately separate from the internal contracts they wrap
(QueryRequest -- Phase 8's guardrails/input_validation.py; PipelineResponse
-- Phase 9's pipeline/schema.py): those two are the pipeline's own
contracts, shaped around what the orchestrator's stages need. The HTTP
layer needs its own shapes for two reasons Section 14 states directly:

  1. "API responses should be versioned/structured and should not expose
     secrets or internal infrastructure details." PipelineResponse is
     honest and complete for internal use, but nothing stops it from
     being handed straight out as an HTTP response body except discipline
     -- an explicit HTTP response model makes the omission (no internal
     config, no raw exception tracebacks) structural instead of just
     "remembered."
  2. The voice endpoint's input is multipart/form-data (an uploaded audio
     file + a language form field), which has no equivalent request-body
     shape in QueryRequest at all -- QueryRequest's audio_size_bytes/
     audio_duration_seconds are metadata *about* audio, not a place to
     put actual bytes.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from backend.guardrails.schema import GuardrailVerdict
from backend.pipeline.schema import PipelineStatus, SourceCitation, StageTimings


class TextQueryHTTPRequest(BaseModel):
    query_text: str = Field(min_length=1)
    language: str


class QueryHTTPResponse(BaseModel):
    """Shared response shape for both /api/text/query and
    /api/voice/query -- Section 8's premise that both entry points feed
    the same downstream pipeline extends naturally to sharing one response
    shape too. Field-for-field mirror of PipelineResponse's public
    surface; deliberately does NOT include anything PipelineResponse
    doesn't already have (no separate "internal debug" fields), so there
    is nothing here that could leak something PipelineResponse itself
    wasn't already comfortable exposing.
    """

    request_id: str
    status: PipelineStatus
    language: str
    answer: str | None = None
    confidence: float | None = None
    grounded: bool | None = None
    sources: list[str] = Field(default_factory=list)
    source_citations: list[SourceCitation] = Field(default_factory=list)
    transcript: str | None = None
    query_type: str | None = None
    stage_timings: StageTimings
    guardrail_verdicts: list[GuardrailVerdict] = Field(default_factory=list)
    error_message: str | None = None


class ComponentStatus(BaseModel):
    """One dependency's health, provenance-only -- a component's `name`
    (e.g. "hashing_dev", "extractive_dev", "sarvam:saaras:v3:transcribe")
    is the same non-secret provenance tag every interface in this
    codebase already carries (EmbeddingProvider.name, Reranker.name,
    AnswerGenerator.name, Transcriber.name) -- never an API key or URL."""

    name: str
    healthy: bool
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str  # "ok" | "degraded"
    components: list[ComponentStatus]


class MetricsResponse(BaseModel):
    """Section 14: "Non-sensitive aggregate latency/usage metrics."
    Aggregates only this running server process's own in-memory record of
    requests it has actually handled (backend/api/metrics_store.py) --
    never raw query text, never a per-user breakdown. Empty until at
    least one request has been recorded; see metrics_store.py for exactly
    what "empty" looks like here rather than a fabricated zero-request
    percentile set.
    """

    total_requests: int
    status_counts: dict[str, int]
    language_counts: dict[str, int]
    total_rag_latency_ms: dict | None = None
    total_voice_to_answer_latency_ms: dict | None = None


class BenchmarkQueryInput(BaseModel):
    query_text: str = Field(min_length=1)
    language: str
    label: str | None = None


class BenchmarkRequest(BaseModel):
    """POST /api/benchmark's body: the caller supplies the query set to
    run (Section 11.3: "representative query set containing multiple
    languages, easy questions, difficult questions, exact-term queries,
    and unsupported queries") -- this endpoint does not ship a hardcoded
    set of its own. Phase 12's evaluation harness is where that
    representative set actually gets built and curated; this endpoint is
    the reusable execution primitive it will call, built now because
    Section 14 lists /api/benchmark as a Phase 11 (API layer) deliverable.
    """

    queries: list[BenchmarkQueryInput] = Field(min_length=1)


class BenchmarkQueryResult(BaseModel):
    query_text: str
    language: str
    label: str | None
    status: PipelineStatus
    total_rag_ms: float | None
    error_message: str | None = None


class BenchmarkResponse(BaseModel):
    """Section 11.3 items 12-13: "Calculate P50/P70/P100 from raw
    measurements. Store benchmark results as JSON/CSV so results are
    reproducible." `results` is the raw per-query measurement Section
    11.3 wants preserved (and this endpoint also writes them to
    benchmark/ on disk -- see main.py); `percentiles` is computed via the
    same backend.evaluation.metrics utility the live /api/metrics
    endpoint uses, so the two never disagree on what "P70" means.

    Honesty note this response deliberately cannot hide: `sample_size`
    is whatever `len(request.queries)` was for this call -- if that's 5,
    this is NOT the Section 11.3 100+/200+ query representative benchmark,
    and nothing about this response claims otherwise. Phase 12 owns
    assembling and running the real representative set through this same
    endpoint/function.
    """

    sample_size: int
    results: list[BenchmarkQueryResult]
    percentiles: dict | None
    results_file: str
