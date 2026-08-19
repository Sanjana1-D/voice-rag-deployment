"""
Transcriber interface — Section 8.1's voice flow entry point:

    MICROPHONE -> AUDIO CAPTURE -> SARVAM STT -> TRANSCRIPT + LANGUAGE -> QUERY ROUTER

Per the build order (Section 27: "dataset first, retrieval second,
generation and guardrails third, voice integration fourth"), Phase 9
defined this interface with only a dev stand-in behind it
(`MockTranscriber`). This phase (10) adds the real implementation,
`SarvamSTTTranscriber` — same real/offline-dev split as `EmbeddingProvider`
(Phase 3) / `Reranker` (Phase 6) / `AnswerGenerator` (Phase 7):

  - Transcriber (ABC): `transcribe(audio_bytes, language_hint) ->
    TranscriptionResult`. `language_hint` is passed through from
    `QueryRequest.language` (Phase 8) — Sarvam's real API can take a
    target-language hint to improve accuracy, per Section 8's "use the
    appropriate Sarvam speech-to-text API" — but the interface always
    returns whatever language it actually detected (`detected_language`),
    which the orchestrator's `detect_language()` stage (Phase 9)
    reconciles against the hint rather than blindly trusting either one.
  - SarvamSTTTranscriber: the real implementation, built against Sarvam's
    documented REST speech-to-text contract (`POST /speech-to-text`,
    confirmed against `docs.sarvam.ai/api-reference/speech-to-text/transcribe`
    on 2026-08-15 — see this module's docstring below for the exact
    request/response shape). Same honest framing as
    `AnthropicAnswerGenerator` (Phase 7): real, not a placeholder, but
    **not live-verified from this sandbox** — unlike Phase 7's Anthropic
    check (api.anthropic.com is reachable here), `api.sarvam.ai` is not
    reachable from this sandbox (see PROGRESS.md's "Known sandbox
    constraints"), so there is no equivalent live confirmation call to
    report. What IS verified here: the request-building and response-
    parsing logic against `httpx.MockTransport`, which intercepts at the
    HTTP transport layer rather than mocking `transcribe()` itself — so
    the test exercises the real header/multipart/JSON-parsing code path,
    just against a fake server response instead of a real one. This is a
    small, deliberate improvement on Phase 7's testing approach:
    `AnthropicAnswerGenerator` calls the module-level `httpx.post()`
    shortcut (which does not accept an injectable transport), so its own
    HTTP-call code path was never exercised by an automated test, only
    a one-off live call during that phase's own build. `SarvamSTTTranscriber`
    instead accepts an injectable `httpx.Client` (defaulting to a real one
    if not supplied), specifically so `httpx.Client(transport=
    httpx.MockTransport(handler))` can stand in for the network in tests
    — flagged explicitly as a deliberate divergence from the earlier
    pattern, not an unexplained inconsistency.
  - MockTranscriber: dependency-free, offline, deterministic dev
    stand-in, unchanged from Phase 9. It does not perform any real speech
    recognition — it cannot, it never looks at the audio bytes' actual
    acoustic content — it exists purely so the orchestrator's voice code
    path is exercisable end-to-end in this sandbox without a live Sarvam
    connection, exactly like `ExtractiveTemplateGenerator` (Phase 7)
    exists to exercise the generation contract without a real LLM.
    Tagged "mock_transcriber_dev" end to end so a `PipelineResponse`
    produced through this path can never be mistaken for a real voice
    demo.

## Sarvam REST speech-to-text contract, as documented (confirmed 2026-08-15)

  POST https://api.sarvam.ai/speech-to-text
  Auth header: api-subscription-key: <SARVAM_API_KEY>
  Body: multipart/form-data
    file            required  the audio file (wav/mp3/aac/aiff/ogg/opus/
                               flac/mp4/m4a/amr/wma/webm/pcm; 16kHz works best)
    model           optional  "saaras:v3" (default) or "saaras:v4"
    mode            optional  transcribe | translate | verbatim | translit |
                               codemix (default: transcribe; saaras:v3 only)
    language_code   optional  BCP-47 code (e.g. "hi-IN") or "unknown" to
                               auto-detect
    with_timestamps optional  bool, default false
  Response 200 (JSON):
    {"request_id": "...", "transcript": "...", "language_code": "hi-IN",
     "language_probability": 0.97}   # language_probability present only
                                       # when language_code was omitted/unknown
  Errors: 400 / 403 / 422 / 429 / 500 / 503, JSON body with an "error" field.

Note: our internal 2-letter language codes (Phase 1's
`backend.guardrails.input_validation.SUPPORTED_LANGUAGES`) do not map
1:1 onto Sarvam's BCP-47 codes by simple `f"{code}-IN"` concatenation —
Odia is the one exception (`or` here, per MSMARCO-XI's convention, vs.
Sarvam's `od-IN`, per ISO 639's `or`/`ory` vs. India's internal `od`
convention for Odia specifically). `_LANGUAGE_CODE_TO_SARVAM` /
`_SARVAM_TO_LANGUAGE_CODE` below are explicit maps, not a naive string
formula, specifically because of that one exception — a formula would
have silently sent the wrong language_code for Odia and either degraded
accuracy or hit a 422 from Sarvam's enum validation.
"""
from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod

import httpx
from pydantic import BaseModel, Field


class TranscriptionRequestError(Exception):
    """Network/API-level failure calling a real STT backend (timeout,
    non-2xx, connection error) — the STT-stage equivalent of Phase 7's
    GenerationRequestError. Raised by real Transcriber implementations
    (SarvamSTTTranscriber), never by MockTranscriber, which has no
    network dependency to fail."""


# Our 14 supported language codes (backend.guardrails.input_validation.
# SUPPORTED_LANGUAGES, Phase 8) mapped to Sarvam's BCP-47 codes, per
# Sarvam's documented enum (docs.sarvam.ai/api-reference/speech-to-text/
# transcribe). "or" -> "od-IN" is the one non-formulaic entry — see
# module docstring.
_LANGUAGE_CODE_TO_SARVAM: dict[str, str] = {
    "as": "as-IN", "bn": "bn-IN", "gu": "gu-IN", "hi": "hi-IN", "kn": "kn-IN",
    "ml": "ml-IN", "mr": "mr-IN", "ne": "ne-IN", "or": "od-IN", "pa": "pa-IN",
    "sa": "sa-IN", "ta": "ta-IN", "te": "te-IN", "ur": "ur-IN",
}
_SARVAM_TO_LANGUAGE_CODE: dict[str, str] = {v: k for k, v in _LANGUAGE_CODE_TO_SARVAM.items()}


class TranscriptionResult(BaseModel):
    text: str
    detected_language: str  # 2-letter code, matches backend.guardrails.input_validation.SUPPORTED_LANGUAGES where real
    stt_ms: float
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    transcriber: str  # provenance, same pattern as EmbeddingProvider.name / Reranker.name / AnswerGenerator.name


class Transcriber(ABC):
    name: str

    @abstractmethod
    def transcribe(self, audio_bytes: bytes, language_hint: str) -> TranscriptionResult:
        raise NotImplementedError


class SarvamSTTTranscriber(Transcriber):
    """Real implementation. See module docstring for the exact contract
    this was built against and what's been verified in this sandbox
    (request/response wiring via a mock HTTP transport) versus what still
    needs a real API key and network access to confirm (an actual live
    transcription)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "saaras:v3",
        mode: str = "transcribe",
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        resolved_key = api_key or os.environ.get("SARVAM_API_KEY")
        if not resolved_key:
            raise SystemExit(
                "SarvamSTTTranscriber needs an API key: set SARVAM_API_KEY in .env."
            )
        self._api_key = resolved_key
        self.model = model
        self.mode = mode
        # SARVAM_STT_ENDPOINT is already declared in .env.example (Phase 0),
        # unused until now — reused here rather than a new env var.
        self.base_url = base_url or os.environ.get("SARVAM_STT_ENDPOINT", "https://api.sarvam.ai/speech-to-text")
        self.timeout_seconds = timeout_seconds or float(os.environ.get("REQUEST_TIMEOUT_SECONDS", 8))
        # Injectable client (defaults to a real one) is what makes this
        # testable via httpx.MockTransport — see module docstring for why
        # this deliberately differs from Phase 7's module-level httpx.post()
        # pattern.
        self._client = client or httpx.Client()
        self.name = f"sarvam:{model}:{mode}"

    def transcribe(self, audio_bytes: bytes, language_hint: str) -> TranscriptionResult:
        language_code = _LANGUAGE_CODE_TO_SARVAM.get(language_hint, "unknown")
        start = time.perf_counter()
        try:
            response = self._client.post(
                self.base_url,
                headers={"api-subscription-key": self._api_key},
                data={"model": self.model, "mode": self.mode, "language_code": language_code},
                files={"file": ("audio.wav", audio_bytes, "audio/wav")},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise TranscriptionRequestError(
                f"{self.name} request failed: HTTP {exc.response.status_code} - {exc.response.text[:500]}"
            ) from exc
        except httpx.RequestError as exc:
            raise TranscriptionRequestError(f"{self.name} request failed: {exc!r}") from exc

        stt_ms = (time.perf_counter() - start) * 1000
        payload = response.json()
        transcript = payload.get("transcript", "")
        sarvam_language_code = payload.get("language_code")
        detected_language = (
            _SARVAM_TO_LANGUAGE_CODE.get(sarvam_language_code, language_hint)
            if sarvam_language_code
            else language_hint
        )
        confidence = payload.get("language_probability")

        return TranscriptionResult(
            text=transcript,
            detected_language=detected_language,
            stt_ms=round(stt_ms, 3),
            confidence=confidence,
            transcriber=self.name,
        )


class MockTranscriber(Transcriber):
    """See module docstring for exactly what this does and does NOT prove
    about real voice transcription."""

    def __init__(self, fixed_response: str | None = None) -> None:
        self.name = "mock_transcriber_dev"
        self._fixed_response = fixed_response

    def transcribe(self, audio_bytes: bytes, language_hint: str) -> TranscriptionResult:
        if not audio_bytes:
            raise ValueError("MockTranscriber received empty audio_bytes — nothing to (mock-)transcribe.")

        start = time.perf_counter()
        if self._fixed_response is not None:
            text = self._fixed_response
        else:
            # Byte-length mode: not remotely real transcription — see
            # module docstring. Only purpose is to prove the pipeline
            # threads different audio payloads through to different
            # output, without a real acoustic model.
            text = f"[mock transcript, {len(audio_bytes)} audio bytes received]"
        stt_ms = (time.perf_counter() - start) * 1000

        return TranscriptionResult(
            text=text,
            detected_language=language_hint,  # MockTranscriber cannot actually detect language; echoes the hint
            stt_ms=round(stt_ms, 3),
            confidence=None,
            transcriber=self.name,
        )


def get_transcriber(name: str = "mock_transcriber_dev", **kwargs) -> Transcriber:
    if name == "mock_transcriber_dev":
        return MockTranscriber(**kwargs)
    if name == "sarvam":
        return SarvamSTTTranscriber(**kwargs)
    raise ValueError(f"Unknown transcriber: {name!r}. Valid options: 'mock_transcriber_dev', 'sarvam'.")

