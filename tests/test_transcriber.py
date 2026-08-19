"""
Unit tests for Phase 10 — Sarvam STT integration (Section 8).

Run: pytest tests/test_transcriber.py -v

Uses httpx.MockTransport to intercept at the HTTP layer (not by mocking
transcribe() itself) — see backend/pipeline/transcriber.py's module
docstring for why this is deliberately more thorough than Phase 7's
AnthropicAnswerGenerator testing was able to be.
"""
from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.pipeline.transcriber import (  # noqa: E402
    SarvamSTTTranscriber,
    TranscriptionRequestError,
    _LANGUAGE_CODE_TO_SARVAM,
    _SARVAM_TO_LANGUAGE_CODE,
    get_transcriber,
)


def _client_with_handler(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# --------------------------------------------------------------------------
# Language code mapping
# --------------------------------------------------------------------------

class TestLanguageCodeMapping:
    def test_all_14_supported_languages_are_mapped(self):
        from backend.guardrails.input_validation import SUPPORTED_LANGUAGES

        assert set(_LANGUAGE_CODE_TO_SARVAM.keys()) == SUPPORTED_LANGUAGES

    def test_odia_maps_to_od_not_or(self):
        # The one non-formulaic entry — see module docstring.
        assert _LANGUAGE_CODE_TO_SARVAM["or"] == "od-IN"

    def test_hindi_maps_formulaically(self):
        assert _LANGUAGE_CODE_TO_SARVAM["hi"] == "hi-IN"

    def test_reverse_mapping_is_consistent(self):
        for our_code, sarvam_code in _LANGUAGE_CODE_TO_SARVAM.items():
            assert _SARVAM_TO_LANGUAGE_CODE[sarvam_code] == our_code

    def test_reverse_mapping_od_in_resolves_to_or(self):
        assert _SARVAM_TO_LANGUAGE_CODE["od-IN"] == "or"


# --------------------------------------------------------------------------
# Construction / API key handling
# --------------------------------------------------------------------------

class TestSarvamConstruction:
    def test_missing_api_key_raises_system_exit(self, monkeypatch):
        monkeypatch.delenv("SARVAM_API_KEY", raising=False)
        with pytest.raises(SystemExit):
            SarvamSTTTranscriber()

    def test_explicit_api_key_bypasses_env(self, monkeypatch):
        monkeypatch.delenv("SARVAM_API_KEY", raising=False)
        t = SarvamSTTTranscriber(api_key="explicit-key")
        assert t._api_key == "explicit-key"

    def test_env_api_key_is_used(self, monkeypatch):
        monkeypatch.setenv("SARVAM_API_KEY", "env-key")
        t = SarvamSTTTranscriber()
        assert t._api_key == "env-key"

    def test_default_base_url_from_env(self, monkeypatch):
        monkeypatch.setenv("SARVAM_API_KEY", "k")
        monkeypatch.delenv("SARVAM_STT_ENDPOINT", raising=False)
        t = SarvamSTTTranscriber()
        assert t.base_url == "https://api.sarvam.ai/speech-to-text"

    def test_name_includes_model_and_mode(self, monkeypatch):
        monkeypatch.setenv("SARVAM_API_KEY", "k")
        t = SarvamSTTTranscriber(model="saaras:v3", mode="transcribe")
        assert t.name == "sarvam:saaras:v3:transcribe"

    def test_factory_returns_sarvam(self, monkeypatch):
        monkeypatch.setenv("SARVAM_API_KEY", "k")
        t = get_transcriber("sarvam")
        assert isinstance(t, SarvamSTTTranscriber)

    def test_factory_rejects_unknown(self):
        with pytest.raises(ValueError):
            get_transcriber("not_a_real_transcriber")


# --------------------------------------------------------------------------
# transcribe() — request building and response parsing, via MockTransport
# --------------------------------------------------------------------------

class TestSarvamTranscribeSuccess:
    def test_successful_transcription_parses_response(self):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert str(request.url) == "https://api.sarvam.ai/speech-to-text"
            assert request.headers["api-subscription-key"] == "test-key"
            return httpx.Response(
                200,
                json={
                    "request_id": "req-123",
                    "transcript": "नमस्ते, आप कैसे हैं?",
                    "language_code": "hi-IN",
                },
            )

        t = SarvamSTTTranscriber(api_key="test-key", client=_client_with_handler(handler))
        result = t.transcribe(b"fake audio bytes", "hi")

        assert result.text == "नमस्ते, आप कैसे हैं?"
        assert result.detected_language == "hi"
        assert result.transcriber == "sarvam:saaras:v3:transcribe"
        assert result.stt_ms >= 0

    def test_sends_correct_multipart_fields(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["content_type"] = request.headers.get("content-type", "")
            captured["body"] = request.content
            return httpx.Response(200, json={"transcript": "ok", "language_code": "ta-IN"})

        t = SarvamSTTTranscriber(api_key="k", client=_client_with_handler(handler))
        t.transcribe(b"audio-bytes-here", "ta")

        assert "multipart/form-data" in captured["content_type"]
        assert b"model" in captured["body"]
        assert b"saaras:v3" in captured["body"]
        assert b"ta-IN" in captured["body"]

    def test_unmapped_language_hint_sends_unknown(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = request.content
            return httpx.Response(200, json={"transcript": "ok", "language_code": None})

        t = SarvamSTTTranscriber(api_key="k", client=_client_with_handler(handler))
        result = t.transcribe(b"audio", "xx")  # not one of our 14 supported codes

        assert b"unknown" in captured["body"]
        # No language_code in response -> falls back to the original hint
        assert result.detected_language == "xx"

    def test_language_probability_captured_when_present(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"transcript": "ok", "language_code": "kn-IN", "language_probability": 0.87}
            )

        t = SarvamSTTTranscriber(api_key="k", client=_client_with_handler(handler))
        result = t.transcribe(b"audio", "unknown")
        assert result.confidence == 0.87
        assert result.detected_language == "kn"


class TestSarvamTranscribeFailure:
    def test_http_error_status_raises_transcription_request_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, json={"error": {"message": "invalid key", "code": "auth_error"}})

        t = SarvamSTTTranscriber(api_key="bad-key", client=_client_with_handler(handler))
        with pytest.raises(TranscriptionRequestError):
            t.transcribe(b"audio", "hi")

    def test_network_error_raises_transcription_request_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        t = SarvamSTTTranscriber(api_key="k", client=_client_with_handler(handler))
        with pytest.raises(TranscriptionRequestError):
            t.transcribe(b"audio", "hi")

    def test_rate_limit_error_raises(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"error": {"message": "rate limited"}})

        t = SarvamSTTTranscriber(api_key="k", client=_client_with_handler(handler))
        with pytest.raises(TranscriptionRequestError):
            t.transcribe(b"audio", "hi")


# --------------------------------------------------------------------------
# Integration with Phase 8's resilience.py — the retry/fallback primitive
# already built for exactly this kind of transient failure.
# --------------------------------------------------------------------------

class TestSarvamWithRetryWrapper:
    def test_transient_failure_then_success_via_with_retry_and_fallback(self):
        from backend.guardrails.resilience import with_retry_and_fallback

        call_count = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            call_count["n"] += 1
            if call_count["n"] < 2:
                return httpx.Response(503, json={"error": {"message": "unavailable"}})
            return httpx.Response(200, json={"transcript": "ok", "language_code": "hi-IN"})

        t = SarvamSTTTranscriber(api_key="k", client=_client_with_handler(handler))

        result, verdict = with_retry_and_fallback(
            lambda: t.transcribe(b"audio", "hi"),
            retryable_exceptions=(TranscriptionRequestError,),
            max_attempts=3,
            min_wait_seconds=0.01,
            max_wait_seconds=0.02,
        )
        assert result.text == "ok"
        assert verdict.passed is True
        assert verdict.details["attempts"] == 2
