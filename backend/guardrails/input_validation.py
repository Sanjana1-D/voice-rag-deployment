"""
Invalid input guardrail — Section 10 table, row 7:

  | Invalid input | Malformed request/audio | Return structured validation
  |                |                          | error                       |

This is the one row in Section 10's table that fires *before* any other
guardrail or pipeline stage even runs — a request can't be checked for
prompt injection, retrieval confidence, etc. if it isn't even a
well-formed request. `QueryRequest` is the schema the future backend API
(Phase 9's harness / Phase 11's FastAPI layer, per Section 14) will accept
at its boundary; it is defined here, in the guardrails package, rather
than in `backend/api/`, because "return a structured validation error for
malformed input" is fundamentally a guardrail concern per this table, and
`backend/api/` (still empty — Phase 9) should import this contract rather
than re-defining request validation itself.

Two request shapes, matching Section 8's premise that both text and voice
queries flow through the same downstream pipeline:
  - text query: `query_text` set, no audio.
  - voice query: `audio_size_bytes`/`audio_duration_seconds` set (the
    actual audio bytes/upload handling is Phase 9/11's job — this module
    validates the request's *metadata*, which is what a size/duration
    guardrail check needs, not the API layer's file-upload plumbing).
Exactly one of the two must be present — Section 10's "malformed request"
includes a request that is neither (empty) or ambiguously both.

`language` is validated against the real 14-language MSMARCO-XI config
list from `docs/DATASET_SCHEMA.md` (Phase 1), not an arbitrary/placeholder
set — a request for a language this corpus doesn't have is exactly the
kind of malformed input this guardrail exists to catch before it reaches
retrieval (Phase 4's BM25 index and Phase 3's Qdrant filter are both
language-scoped and would simply return nothing for an unknown code,
which is a worse failure mode than a clear upfront validation error).

Size/duration limits default to `.env.example`'s existing
MAX_AUDIO_DURATION_SECONDS / MAX_UPLOAD_SIZE_MB values (Phase 0) — reusing
the already-declared config rather than inventing new constants.
"""
from __future__ import annotations

import os

from pydantic import BaseModel, Field, model_validator

from backend.guardrails.schema import GuardrailAction, GuardrailStage, GuardrailVerdict

# The 14 MSMARCO-XI language configs, per docs/DATASET_SCHEMA.md (Phase 1):
# "14 language configs: as bn gu hi kn ml mr ne or pa sa ta te ur"
SUPPORTED_LANGUAGES = frozenset(
    ["as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "ta", "te", "ur"]
)


class QueryRequestValidationError(Exception):
    """Raised by validate_query_request() when a QueryRequest fails
    guardrail-level validation (as opposed to pydantic's own type/shape
    validation, which QueryRequest's constructor already enforces)."""


class QueryRequest(BaseModel):
    """The request contract for both text and voice queries (Section 8's
    premise: one downstream pipeline for both). Pydantic enforces basic
    shape (types, the two structural validators below) at construction
    time; `validate_query_request()` below layers the guardrail-specific
    checks (language support, size/duration limits against configured
    maxima) on top, since those limits are runtime-configurable via env
    vars and shouldn't be hardcoded into the schema itself.
    """

    query_text: str | None = None
    language: str
    audio_size_bytes: int | None = Field(default=None, ge=0)
    audio_duration_seconds: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _exactly_one_input_mode(self) -> "QueryRequest":
        has_text = self.query_text is not None and self.query_text.strip() != ""
        has_audio = self.audio_size_bytes is not None or self.audio_duration_seconds is not None
        if has_text and has_audio:
            raise ValueError("QueryRequest must not set both query_text and audio fields — exactly one input mode.")
        if not has_text and not has_audio:
            raise ValueError("QueryRequest must set either query_text or audio fields — request has no input.")
        return self

    @model_validator(mode="after")
    def _audio_duration_requires_size(self) -> "QueryRequest":
        """`audio_size_bytes` is always computable from real uploaded
        bytes (`len(audio_bytes)`) and is required whenever audio mode is
        used. `audio_duration_seconds` is independently optional: real
        duration extraction depends on the audio container format (Phase
        11's voice endpoint only parses WAV via the stdlib `wave` module —
        webm/ogg/mp3 uploads, entirely plausible from a browser's
        MediaRecorder, legitimately can't get a duration without a
        heavier decoding dependency this project doesn't pull in).
        `validate_query_request()` below already null-checks
        `audio_duration_seconds` before comparing it against the max —
        this validator originally required both-or-neither, which was
        stricter than that downstream check actually needs and would
        have rejected every non-WAV voice upload outright. Caught during
        Phase 11 (backend/api/main.py's voice endpoint) hitting this
        exact case with a real webm-shaped upload; loosened here rather
        than worked around in the API layer, since the API layer was
        correct to pass through a size-known/duration-unknown request.
        The one combination that's still nonsensical and stays rejected:
        a duration without a known size.
        """
        if self.audio_duration_seconds is not None and self.audio_size_bytes is None:
            raise ValueError(
                "QueryRequest: audio_duration_seconds set without audio_size_bytes — "
                "size should always be known for real audio bytes."
            )
        return self


def validate_query_request(
    request: QueryRequest,
    *,
    max_audio_duration_seconds: float | None = None,
    max_upload_size_mb: float | None = None,
) -> GuardrailVerdict:
    """Guardrail-level checks beyond QueryRequest's own pydantic
    validation: language support and audio size/duration limits.
    Defaults are read from the same env vars `.env.example` already
    declares (MAX_AUDIO_DURATION_SECONDS, MAX_UPLOAD_SIZE_MB) so this
    stays configurable without new constants; falls back to
    `.env.example`'s own default values (30s / 10MB) when unset, matching
    what a fresh `.env` copied from `.env.example` would contain.
    """
    resolved_max_duration = max_audio_duration_seconds or float(
        os.environ.get("MAX_AUDIO_DURATION_SECONDS", 30)
    )
    resolved_max_size_mb = max_upload_size_mb or float(os.environ.get("MAX_UPLOAD_SIZE_MB", 10))

    if request.language not in SUPPORTED_LANGUAGES:
        return GuardrailVerdict(
            stage=GuardrailStage.INVALID_INPUT,
            check_name="query_request_validator",
            passed=False,
            action=GuardrailAction.REJECT_REQUEST,
            reason=f"language '{request.language}' is not one of the {len(SUPPORTED_LANGUAGES)} supported corpus languages.",
            details={"language": request.language, "supported_languages": sorted(SUPPORTED_LANGUAGES)},
        )

    if request.audio_duration_seconds is not None and request.audio_duration_seconds > resolved_max_duration:
        return GuardrailVerdict(
            stage=GuardrailStage.INVALID_INPUT,
            check_name="query_request_validator",
            passed=False,
            action=GuardrailAction.REJECT_REQUEST,
            reason=(
                f"audio_duration_seconds {request.audio_duration_seconds} exceeds the maximum "
                f"{resolved_max_duration} (MAX_AUDIO_DURATION_SECONDS)."
            ),
            details={"audio_duration_seconds": request.audio_duration_seconds, "max_audio_duration_seconds": resolved_max_duration},
        )

    if request.audio_size_bytes is not None:
        max_size_bytes = resolved_max_size_mb * 1024 * 1024
        if request.audio_size_bytes > max_size_bytes:
            return GuardrailVerdict(
                stage=GuardrailStage.INVALID_INPUT,
                check_name="query_request_validator",
                passed=False,
                action=GuardrailAction.REJECT_REQUEST,
                reason=(
                    f"audio_size_bytes {request.audio_size_bytes} exceeds the maximum "
                    f"{int(max_size_bytes)} bytes ({resolved_max_size_mb} MB, MAX_UPLOAD_SIZE_MB)."
                ),
                details={"audio_size_bytes": request.audio_size_bytes, "max_upload_size_mb": resolved_max_size_mb},
            )

    return GuardrailVerdict(
        stage=GuardrailStage.INVALID_INPUT,
        check_name="query_request_validator",
        passed=True,
        action=GuardrailAction.ALLOW,
        reason="Request passed language and size/duration validation.",
        details={"language": request.language},
    )
