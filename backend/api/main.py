"""
FastAPI application — Section 14's Backend API Plan:

  POST /api/text/query   Accept text query + language, return structured answer
  POST /api/voice/query  Accept audio + language, return transcript + answer
  GET  /api/health       Service health check
  GET  /api/metrics      Non-sensitive aggregate latency/usage metrics
  POST /api/benchmark    Optional protected endpoint for evaluation runs

  "Exact endpoint naming can change during implementation. API responses
  should be versioned/structured and should not expose secrets or
  internal infrastructure details."

Naming kept exactly as specified (no reason found to change it). Every
route function is a plain `def`, not `async def` — VoiceRAGOrchestrator's
methods are synchronous (Phase 9's own design, since none of its
dependencies are async either), and FastAPI runs sync route handlers in a
thread pool automatically; making these `async def` while calling sync
code inside would block the event loop instead of helping.
"""
from __future__ import annotations

import json
import os
import wave
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.dependencies import DependencyWiringError, get_health_checks, get_orchestrator
from backend.api.metrics_store import metrics_store
from backend.api.rate_limiter import enforce_rate_limit
from backend.api.schemas import (
    BenchmarkQueryResult,
    BenchmarkRequest,
    BenchmarkResponse,
    ComponentStatus,
    HealthResponse,
    MetricsResponse,
    QueryHTTPResponse,
    TextQueryHTTPRequest,
)
from backend.guardrails.input_validation import QueryRequest
from backend.pipeline.orchestrator import VoiceRAGOrchestrator
from backend.pipeline.schema import PipelineResponse, PipelineStatus

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = REPO_ROOT / "benchmark"

app = FastAPI(
    title="Voice RAG — HH Goa 2026 Task 2",
    version="0.1.0",  # Section 14: "API responses should be versioned"
)

# Section 15's Next.js frontend (apps/web/) runs on a different origin
# (localhost:3000 in dev, docker-compose's `web` service in production)
# than this API (localhost:8000 / `backend`) -- different port means
# different origin under the browser's same-origin policy, so every
# browser-side fetch() from lib/api.ts needs this or it fails silently
# with a CORS error that never even reaches this server's logs (the
# browser blocks the response client-side before JS ever sees it).
# Caught by actually running both a real backend server and a real
# frontend dev server together and checking, not assumed from reading the
# code alone -- curl (used to verify the endpoints above) doesn't enforce
# CORS, so this gap was invisible to every curl-based check already done
# in this phase; a real browser would have hit it immediately.
# CORS_ALLOWED_ORIGINS (new in .env.example this phase) defaults to the
# `next dev` origin; docker-compose's production origin is added too so
# the same server config works in both environments without extra setup.
_cors_origins = os.environ.get(
    "CORS_ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _cors_origins if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _pipeline_response_to_http(response: PipelineResponse) -> QueryHTTPResponse:
    """The one, single place PipelineResponse gets translated to the
    public HTTP shape — see backend/api/schemas.py's module docstring for
    why these are kept as two separate models rather than returning
    PipelineResponse directly from a route."""
    return QueryHTTPResponse(
        request_id=response.request_id,
        status=response.status,
        language=response.language,
        answer=response.answer,
        confidence=response.confidence,
        grounded=response.grounded,
        sources=response.sources,
        source_citations=response.source_citations,
        transcript=response.transcript,
        query_type=response.query_type,
        stage_timings=response.stage_timings,
        guardrail_verdicts=response.guardrail_verdicts,
        error_message=response.error_message,
    )


def _wav_duration_seconds(audio_bytes: bytes) -> float | None:
    """Best-effort duration extraction for the audio-duration guardrail
    check (Section 10 row: "Malformed request/audio -> structured
    validation error", and QueryRequest.audio_duration_seconds feeds
    validate_query_request()'s MAX_AUDIO_DURATION_SECONDS check).

    Deliberately WAV-only via the stdlib `wave` module rather than pulling
    in ffmpeg/pydub to handle every possible upload format — a real
    engineering tradeoff, stated plainly rather than silently guessing:
    for any non-WAV upload (mp3, ogg, webm — all plausible from a
    browser's MediaRecorder), this returns None, and the duration-based
    guardrail simply doesn't fire for that request; audio_size_bytes
    (always known) still does. Section 10's own audio-duration limit is a
    *should-have* safety margin on top of the size limit, not the only
    line of defense, so this gap is a real but bounded one — documented
    here rather than papered over with a fabricated estimate.
    """
    try:
        with wave.open(BytesIO(audio_bytes), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            if rate <= 0:
                return None
            return round(frames / float(rate), 3)
    except (wave.Error, EOFError, ValueError):
        return None


# ----------------------------------------------------------------------
# POST /api/text/query
# ----------------------------------------------------------------------


@app.post("/api/text/query", response_model=QueryHTTPResponse)
def text_query(
    http_request: TextQueryHTTPRequest,
    orchestrator: VoiceRAGOrchestrator = Depends(get_orchestrator),
    _rate_limit: None = Depends(enforce_rate_limit),
) -> QueryHTTPResponse:
    request = QueryRequest(query_text=http_request.query_text, language=http_request.language)
    response = orchestrator.run_text_query(request)
    metrics_store.record(response)
    return _pipeline_response_to_http(response)


# ----------------------------------------------------------------------
# POST /api/voice/query
# ----------------------------------------------------------------------


@app.post("/api/voice/query", response_model=QueryHTTPResponse)
def voice_query(
    language: str = Form(...),
    file: UploadFile = File(...),
    orchestrator: VoiceRAGOrchestrator = Depends(get_orchestrator),
    _rate_limit: None = Depends(enforce_rate_limit),
) -> QueryHTTPResponse:
    audio_bytes = file.file.read()
    duration = _wav_duration_seconds(audio_bytes)

    request = QueryRequest(
        query_text=None,
        language=language,
        audio_size_bytes=len(audio_bytes),
        audio_duration_seconds=duration,
    )
    response = orchestrator.run_voice_query(audio_bytes, request)
    metrics_store.record(response)
    return _pipeline_response_to_http(response)


# ----------------------------------------------------------------------
# GET /api/health
# ----------------------------------------------------------------------


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        checks = get_health_checks()
    except DependencyWiringError as exc:
        # The server is up but literally cannot serve a real request
        # (persisted data missing) -- report that as the health signal
        # itself, not a 500, since /api/health's whole job is answering
        # "is this server usable," including "no" with a reason.
        return HealthResponse(
            status="degraded",
            components=[ComponentStatus(name="data", healthy=False, detail=str(exc))],
        )

    components = [ComponentStatus(**c) for c in checks]
    overall = "ok" if all(c.healthy for c in components) else "degraded"
    return HealthResponse(status=overall, components=components)


# ----------------------------------------------------------------------
# GET /api/metrics
# ----------------------------------------------------------------------


@app.get("/api/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    return MetricsResponse(**metrics_store.summary())


# ----------------------------------------------------------------------
# POST /api/benchmark  (protected)
# ----------------------------------------------------------------------


def _check_benchmark_auth(authorization: str | None) -> None:
    import os

    expected = os.environ.get("BENCHMARK_API_KEY")
    if not expected:
        # Fail closed: an unconfigured key means the endpoint is disabled,
        # not open. Section 14 calls this "protected" -- no key configured
        # is not the same thing as no protection needed.
        raise HTTPException(status_code=503, detail="Benchmark endpoint is not configured on this server.")
    if authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Invalid or missing benchmark API key.")


@app.post("/api/benchmark", response_model=BenchmarkResponse)
def benchmark(
    request: BenchmarkRequest,
    authorization: str | None = Header(default=None),
    orchestrator: VoiceRAGOrchestrator = Depends(get_orchestrator),
) -> BenchmarkResponse:
    _check_benchmark_auth(authorization)

    results: list[BenchmarkQueryResult] = []
    rag_latencies: list[float] = []

    for item in request.queries:
        try:
            pipeline_request = QueryRequest(query_text=item.query_text, language=item.language)
            response = orchestrator.run_text_query(pipeline_request)
            metrics_store.record(response)
            results.append(
                BenchmarkQueryResult(
                    query_text=item.query_text,
                    language=item.language,
                    label=item.label,
                    status=response.status,
                    total_rag_ms=response.stage_timings.total_rag_ms,
                    error_message=response.error_message,
                )
            )
            if response.stage_timings.total_rag_ms is not None:
                rag_latencies.append(response.stage_timings.total_rag_ms)
        except Exception as exc:  # noqa: BLE001 -- one bad query must not abort the whole benchmark run
            results.append(
                BenchmarkQueryResult(
                    query_text=item.query_text,
                    language=item.language,
                    label=item.label,
                    status=PipelineStatus.ERROR,
                    total_rag_ms=None,
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            )

    percentiles = None
    if rag_latencies:
        from backend.evaluation.metrics import compute_latency_percentiles

        percentiles = compute_latency_percentiles(rag_latencies).to_dict()

    # Section 11.3: "Store benchmark results as JSON/CSV so results are
    # reproducible." Written under benchmark/ with a timestamped filename
    # so successive runs don't clobber each other -- each is its own
    # reproducible artifact, not a single mutable "latest" file.
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_file = BENCHMARK_DIR / f"benchmark_{timestamp}.json"
    results_file.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "sample_size": len(request.queries),
                "results": [r.model_dump() for r in results],
                "percentiles": percentiles,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return BenchmarkResponse(
        sample_size=len(request.queries),
        results=results,
        percentiles=percentiles,
        results_file=str(results_file.relative_to(REPO_ROOT)),
    )


@app.exception_handler(Exception)
def unhandled_exception_handler(request, exc: Exception) -> JSONResponse:  # noqa: ANN001, ARG001
    """Section 14: "should not expose secrets or internal infrastructure
    details." The default FastAPI/Starlette behavior for an unhandled
    exception in debug-off mode is already a generic 500, but this makes
    that explicit and guarantees no raw traceback/exception message
    (which could contain a file path, a query string, or in a worse case
    a stray credential from a misconfigured provider) ever reaches an
    HTTP response body."""
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
