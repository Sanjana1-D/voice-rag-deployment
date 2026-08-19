"""
Unit tests for Phase 11 -- backend API layer (Section 14).

Uses FastAPI's TestClient against the REAL dependency-wired app (real
persisted Phase 1-6 data in this repo, offline-dev component providers --
same providers every earlier phase's own tests already exercise, not
mocks reinvented at this layer). Requires data/processed/{chunks,bm25}
and a built local Qdrant index (data/processed/qdrant_local) to exist --
see conftest.py fixture below, which builds the index once for the test
session if it's missing, the same way scripts/build_index.py would.

Run: pytest tests/test_api.py -v
"""
from __future__ import annotations

import os
import sys
import wave
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import Request

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.api.dependencies import reset_cached_dependencies  # noqa: E402


def _make_wav_bytes(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        n_frames = int(seconds * rate)
        w.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


@pytest.fixture(scope="module")
def qdrant_index_ready():
    """The API needs an actual populated local Qdrant collection to wire
    up (see dependencies.py's own docstring: it wires to persisted data,
    it does not build it). Build it once per test module run if missing --
    mirrors what scripts/build_index.py does, so these tests are
    self-contained (runnable via `pytest tests/test_api.py` alone, not
    only as part of a full `pytest tests/` run that happens to build it
    as a side effect of an earlier test file)."""
    qdrant_local_path = REPO_ROOT / "data" / "processed" / "qdrant_local"
    if not qdrant_local_path.exists() or not any(qdrant_local_path.iterdir()):
        import subprocess

        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "build_index.py"), "--recreate"],
            check=True,
            cwd=str(REPO_ROOT),
            capture_output=True,
        )
    yield


@pytest.fixture(scope="module")
def app_client(qdrant_index_ready):
    """Built ONCE per test module, not per test. This isn't just a speed
    optimization: local/embedded Qdrant (QdrantClient(path=...)) holds a
    file lock on data/processed/qdrant_local/ for as long as the client
    is alive. Constructing a fresh QdrantVectorStore -> fresh QdrantClient
    against that same path in every single test (via a function-scoped
    reset_cached_dependencies()) raced the previous test's client
    releasing its lock, and intermittently failed with a real
    `BlockingIOError: [Errno 11] Resource temporarily unavailable` from
    portalocker — caught during Phase 11 test-writing, not a theoretical
    concern. Building the orchestrator once per module also better
    matches production reality: a running server keeps exactly one
    orchestrator for its whole lifetime (see dependencies.py's own
    reset_cached_dependencies() docstring), so a module-scoped singleton
    here is the *more* faithful test setup, not a compromise.
    """
    import os

    os.environ["EMBEDDING_PROVIDER"] = "hashing_dev"
    os.environ["RERANKER_PROVIDER"] = "lexical_overlap_dev"
    os.environ["GENERATOR_PROVIDER"] = "extractive_dev"
    os.environ["TRANSCRIBER_PROVIDER"] = "mock_transcriber_dev"
    os.environ.pop("QDRANT_URL", None)
    os.environ.pop("BENCHMARK_API_KEY", None)
    reset_cached_dependencies()

    from backend.api.rate_limiter import rate_limiter as _rate_limiter

    _rate_limiter.reset()

    from fastapi.testclient import TestClient

    from backend.api.main import app

    with TestClient(app) as c:
        yield c

    reset_cached_dependencies()


@pytest.fixture()
def client(app_client, monkeypatch):
    """Function-scoped wrapper around the module-shared app_client: resets
    only the cheap, genuinely per-test-appropriate in-memory state
    (metrics_store's counters) and env vars each test might set (e.g.
    BENCHMARK_API_KEY via monkeypatch, auto-reverted after each test) --
    never reconstructs the orchestrator/Qdrant client itself."""
    monkeypatch.delenv("BENCHMARK_API_KEY", raising=False)

    from backend.api.metrics_store import metrics_store

    metrics_store._status_counts.clear()  # noqa: SLF001 -- test-only reset of the module singleton
    metrics_store._language_counts.clear()  # noqa: SLF001
    metrics_store._total_rag_ms.clear()  # noqa: SLF001
    metrics_store._total_voice_to_answer_ms.clear()  # noqa: SLF001
    metrics_store._total_requests = 0  # noqa: SLF001

    yield app_client


class TestHealthEndpoint:
    def test_returns_200(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200

    def test_reports_ok_when_all_components_healthy(self, client):
        r = client.get("/api/health")
        body = r.json()
        assert body["status"] == "ok"
        component_names = {c["name"] for c in body["components"]}
        assert any("qdrant" in n for n in component_names)
        assert "extractive_dev" in component_names
        assert "mock_transcriber_dev" in component_names

    def test_never_exposes_a_url_or_key_in_component_detail(self, client):
        r = client.get("/api/health")
        body_text = r.text.lower()
        assert "api_key" not in body_text
        assert "://" not in body_text or "qdrant_local" in body_text  # allow local path mentions, not real URLs/keys


class TestTextQueryEndpoint:
    def test_returns_200_and_success_status_for_answerable_query(self, client):
        r = client.post("/api/text/query", json={"query_text": "Who wrote the Indian constitution?", "language": "hi"})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "success"
        assert body["answer"]
        assert body["sources"]

    def test_refuses_gracefully_for_unrelated_query(self, client):
        r = client.post("/api/text/query", json={"query_text": "asdkjaslkdj unrelated nonsense", "language": "hi"})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "refused"
        assert body["answer"] is None

    def test_empty_query_text_rejected_by_request_validation(self, client):
        r = client.post("/api/text/query", json={"query_text": "", "language": "hi"})
        assert r.status_code == 422  # pydantic min_length=1 on TextQueryHTTPRequest

    def test_missing_language_rejected(self, client):
        r = client.post("/api/text/query", json={"query_text": "hello"})
        assert r.status_code == 422

    def test_response_includes_stage_timings(self, client):
        r = client.post("/api/text/query", json={"query_text": "What is the capital of India?", "language": "hi"})
        body = r.json()
        assert body["stage_timings"]["total_rag_ms"] is not None
        assert body["stage_timings"]["stt_ms"] is None  # text query -> no STT stage

    def test_response_includes_candidate_counts(self, client):
        r = client.post("/api/text/query", json={"query_text": "What is the capital of India?", "language": "hi"})
        body = r.json()
        assert body["stage_timings"]["retrieved_candidate_count"] is not None
        assert body["stage_timings"]["reranked_candidate_count"] is not None
        assert body["stage_timings"]["retrieved_candidate_count"] >= body["stage_timings"]["reranked_candidate_count"]

    def test_response_includes_source_citations_with_real_text(self, client):
        r = client.post("/api/text/query", json={"query_text": "Who wrote the Indian constitution?", "language": "hi"})
        body = r.json()
        assert body["status"] == "success"
        assert len(body["source_citations"]) > 0
        assert len(body["source_citations"]) == len(body["sources"])
        citation = body["source_citations"][0]
        assert citation["chunk_id"] in body["sources"]
        assert citation["text"]
        assert citation["language"] == body["language"]

    def test_response_includes_guardrail_verdicts(self, client):
        r = client.post("/api/text/query", json={"query_text": "What is the capital of India?", "language": "hi"})
        body = r.json()
        assert len(body["guardrail_verdicts"]) > 0


class TestRateLimiting:
    """Section 17: 'Add basic rate limiting on public endpoints.'
    RATE_LIMIT_PER_MINUTE sat unused in .env.example since Phase 0 --
    this exercises the real fix, not a reimplementation of it. Uses a
    dependency override with its own low-limit InMemoryRateLimiter rather
    than actually sending 61 requests against the real 60/min singleton:
    faster, and doesn't touch the same singleton every other test in this
    module relies on staying unthrottled (see app_client's own
    rate_limiter.reset() for why that matters here)."""

    def test_exceeding_limit_returns_429_with_retry_after(self, app_client):
        from backend.api.main import app
        from backend.api.rate_limiter import InMemoryRateLimiter, enforce_rate_limit

        strict_limiter = InMemoryRateLimiter(requests_per_minute=2)

        def _strict_check(request: Request) -> None:
            strict_limiter.check(request.client.host if request.client else "unknown")

        app.dependency_overrides[enforce_rate_limit] = _strict_check
        try:
            payload = {"query_text": "What is the capital of India?", "language": "hi"}
            r1 = app_client.post("/api/text/query", json=payload)
            r2 = app_client.post("/api/text/query", json=payload)
            r3 = app_client.post("/api/text/query", json=payload)
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r3.status_code == 429
            assert "Retry-After" in r3.headers
        finally:
            # Real cleanup, not just best-effort -- an override left in
            # place would silently throttle every OTHER test in this
            # module that runs after this one in the same session.
            app.dependency_overrides.pop(enforce_rate_limit, None)

    def test_disabled_rate_limit_never_blocks(self):
        from backend.api.rate_limiter import InMemoryRateLimiter

        disabled = InMemoryRateLimiter(requests_per_minute=0)
        for _ in range(10):
            disabled.check("same-client")  # must never raise

    def test_health_and_metrics_are_not_rate_limited(self, client):
        # /api/health and /api/metrics are cheap reads with no external
        # API calls behind them -- Section 17's limiter targets the
        # expensive public endpoints (text/voice query), not these.
        for _ in range(5):
            assert client.get("/api/health").status_code in (200, 503)
            assert client.get("/api/metrics").status_code == 200


class TestVoiceQueryEndpoint:
    def test_returns_200_with_wav_upload(self, client):
        wav_bytes = _make_wav_bytes(seconds=1.0)
        r = client.post(
            "/api/voice/query",
            data={"language": "hi"},
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["transcript"] is not None  # mock transcriber always returns something

    def test_stt_stage_timing_populated(self, client):
        wav_bytes = _make_wav_bytes(seconds=0.5)
        r = client.post(
            "/api/voice/query",
            data={"language": "hi"},
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
        )
        body = r.json()
        assert body["stage_timings"]["stt_ms"] is not None
        assert body["stage_timings"]["total_voice_to_answer_ms"] is not None

    def test_non_wav_bytes_still_accepted_duration_just_unknown(self, client):
        # Section 10's duration guardrail simply won't fire for this
        # upload (see main.py's _wav_duration_seconds docstring) -- the
        # request should still be processed, not rejected outright.
        garbage = b"this is not a real audio file at all, just bytes"
        r = client.post(
            "/api/voice/query",
            data={"language": "hi"},
            files={"file": ("test.webm", garbage, "audio/webm")},
        )
        assert r.status_code == 200

    def test_missing_language_form_field_rejected(self, client):
        wav_bytes = _make_wav_bytes(seconds=0.5)
        r = client.post("/api/voice/query", files={"file": ("test.wav", wav_bytes, "audio/wav")})
        assert r.status_code == 422


class TestMetricsEndpoint:
    def test_empty_before_any_requests(self, client):
        r = client.get("/api/metrics")
        body = r.json()
        assert body["total_requests"] == 0
        assert body["total_rag_latency_ms"] is None  # no fabricated zero-sample percentiles

    def test_accumulates_across_requests(self, client):
        client.post("/api/text/query", json={"query_text": "Who wrote the Indian constitution?", "language": "hi"})
        client.post("/api/text/query", json={"query_text": "unrelated gibberish", "language": "hi"})

        r = client.get("/api/metrics")
        body = r.json()
        assert body["total_requests"] == 2
        assert body["total_rag_latency_ms"]["count"] == 2
        assert set(body["status_counts"].keys()) <= {"success", "refused", "error", "rejected_input"}

    def test_never_includes_raw_query_text(self, client):
        client.post("/api/text/query", json={"query_text": "a very specific unique phrase xyzzyplugh", "language": "hi"})
        r = client.get("/api/metrics")
        assert "xyzzyplugh" not in r.text


class TestBenchmarkEndpoint:
    def test_unconfigured_key_fails_closed(self, client):
        r = client.post("/api/benchmark", json={"queries": [{"query_text": "test", "language": "hi"}]})
        assert r.status_code == 503

    def test_wrong_key_rejected(self, client, monkeypatch):
        monkeypatch.setenv("BENCHMARK_API_KEY", "correct-key")
        r = client.post(
            "/api/benchmark",
            json={"queries": [{"query_text": "test", "language": "hi"}]},
            headers={"Authorization": "Bearer wrong-key"},
        )
        assert r.status_code == 401

    def test_correct_key_runs_and_returns_percentiles(self, client, monkeypatch, tmp_path):
        monkeypatch.setenv("BENCHMARK_API_KEY", "correct-key")
        r = client.post(
            "/api/benchmark",
            json={
                "queries": [
                    {"query_text": "Who wrote the Indian constitution?", "language": "hi", "label": "exact_term"},
                    {"query_text": "What is the capital of India?", "language": "hi", "label": "easy"},
                ]
            },
            headers={"Authorization": "Bearer correct-key"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["sample_size"] == 2
        assert len(body["results"]) == 2
        assert body["percentiles"]["count"] == 2
        assert body["results_file"]

    def test_empty_query_list_rejected(self, client, monkeypatch):
        monkeypatch.setenv("BENCHMARK_API_KEY", "correct-key")
        r = client.post("/api/benchmark", json={"queries": []}, headers={"Authorization": "Bearer correct-key"})
        assert r.status_code == 422  # pydantic min_length=1 on BenchmarkRequest.queries

    def test_writes_results_file_to_benchmark_dir(self, client, monkeypatch):
        monkeypatch.setenv("BENCHMARK_API_KEY", "correct-key")
        r = client.post(
            "/api/benchmark",
            json={"queries": [{"query_text": "What is the capital of India?", "language": "hi"}]},
            headers={"Authorization": "Bearer correct-key"},
        )
        results_file = REPO_ROOT / r.json()["results_file"]
        assert results_file.exists()
        results_file.unlink()  # clean up after ourselves -- don't leave test artifacts in benchmark/


class TestNoRawExceptionLeakage:
    def test_unhandled_error_returns_generic_message(self, app_client, monkeypatch):
        # Starlette's TestClient re-raises server exceptions by default
        # (useful for debugging most tests) — that would bypass our
        # custom exception_handler entirely and make this test check the
        # wrong thing. raise_server_exceptions=False here specifically
        # exercises the real HTTP-response behavior a real client over
        # the network would see.
        from fastapi.testclient import TestClient

        from backend.api import main as main_module

        def broken_record(*args, **kwargs):
            raise RuntimeError("some internal detail that should never reach the client")

        monkeypatch.setattr(main_module.metrics_store, "record", broken_record)

        with TestClient(main_module.app, raise_server_exceptions=False) as c:
            r = c.post("/api/text/query", json={"query_text": "What is the capital of India?", "language": "hi"})

        assert r.status_code == 500
        assert "RuntimeError" not in r.text
        assert "some internal detail" not in r.text
        assert r.json() == {"detail": "Internal server error."}


class TestCorsHeaders:
    """Regression coverage for a real bug caught by actually running a
    frontend dev server against a real backend server together (not by
    reading the code): without CORSMiddleware, curl-based checks (used
    everywhere else in this file) all pass fine -- curl doesn't enforce
    CORS -- but a real browser silently blocks every fetch() from
    apps/web/lib/api.ts, since localhost:3000 and localhost:8000 are
    different origins. These tests check the actual response headers a
    browser's CORS enforcement reads, not just a 200 status code, so a
    future change that accidentally removes/narrows the middleware fails
    a test instead of only failing silently in a real browser again."""

    def test_preflight_request_allows_configured_origin(self, client, monkeypatch):
        monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "http://localhost:3000")
        r = client.options(
            "/api/text/query",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert r.status_code == 200
        assert r.headers["access-control-allow-origin"] == "http://localhost:3000"

    def test_actual_request_includes_cors_header(self, client):
        r = client.post(
            "/api/text/query",
            headers={"Origin": "http://localhost:3000"},
            json={"query_text": "What is the capital of India?", "language": "hi"},
        )
        assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"

    def test_disallowed_origin_gets_no_cors_header(self, client):
        # Starlette's CORSMiddleware doesn't reject the request outright
        # (that's not how browser CORS works -- the server still responds,
        # the *browser* is what refuses to hand the response to JS); what
        # it does is omit the allow-origin header for an origin that isn't
        # in the configured list, which is exactly what a browser checks
        # for before releasing the response to calling code.
        r = client.post(
            "/api/text/query",
            headers={"Origin": "http://evil.example.com"},
            json={"query_text": "What is the capital of India?", "language": "hi"},
        )
        assert "access-control-allow-origin" not in r.headers
