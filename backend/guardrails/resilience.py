"""
Service failure guardrail — Section 10 table, row 6:

  | Service failure | Timeout/API/network error | Retry, fallback, or clear
  |                  |                            | error                    |

Every real (non-dev) external call in this codebase — Qdrant (Phase 3),
the Sarvam STT client (Phase 10, not yet built), and
AnthropicAnswerGenerator (Phase 7) — can fail with a timeout, a non-2xx
response, or a connection error. Phase 7 already raises a dedicated
`GenerationRequestError` for exactly this in `generator.py` rather than
letting a raw `httpx` exception escape; this module is the general-purpose
retry/fallback wrapper Section 10 asks for, usable around *any* such call
(generation, and later STT), not reimplemented per-stage.

Uses `tenacity` (already a hard dependency — requirements.txt's
"Reliability / orchestration" section lists it for exactly this purpose,
unused until now) rather than hand-rolling retry/backoff logic: retrying
correctly (exponential backoff, jitter, a stop condition, not swallowing
unrelated exceptions) is a solved problem and a library gets it right in
ways a first attempt at hand-rolled retry logic often doesn't.

`with_retry_and_fallback()` is deliberately a single small wrapper around
tenacity rather than a bigger abstraction, because the harder design
question here — *what* should be retried, how many times, with what
backoff, and what the fallback response should look like per pipeline
stage — is genuinely Phase 9's job (the orchestration harness is where
per-stage timeout/fallback policy actually gets decided and wired
end-to-end, per Section 13). This module supplies the primitive; it does
not pretend to be the harness.
"""
from __future__ import annotations

import logging
from typing import Callable, TypeVar

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from backend.guardrails.schema import GuardrailAction, GuardrailStage, GuardrailVerdict

logger = logging.getLogger(__name__)

T = TypeVar("T")


class ServiceFailureError(Exception):
    """Raised by with_retry_and_fallback() when every retry attempt is
    exhausted and no fallback was supplied — a "clear error", per Section
    10's action column, rather than an unhandled exception of whatever
    type the underlying client happened to raise."""


def with_retry_and_fallback(
    fn: Callable[[], T],
    *,
    retryable_exceptions: tuple[type[Exception], ...],
    max_attempts: int = 3,
    min_wait_seconds: float = 0.1,
    max_wait_seconds: float = 2.0,
    fallback: Callable[[], T] | None = None,
    operation_name: str = "operation",
) -> tuple[T, GuardrailVerdict]:
    """Calls `fn()` with exponential-backoff retry on `retryable_exceptions`.
    On success (first try or after retries), returns (result, an ALLOW
    verdict noting how many attempts it took). On exhausting all retries:
    if `fallback` is supplied, calls it and returns (fallback_result, a
    FALLBACK verdict); otherwise raises ServiceFailureError (the "clear
    error" path) after logging the exhausted attempts.

    `retryable_exceptions` is required (no default) on purpose: this
    wrapper must never silently retry an exception type its caller didn't
    explicitly opt into (e.g. retrying a GenerationValidationError — a
    malformed-output bug — would just waste the retry budget on a failure
    that re-running won't fix; only genuine transient failures like
    GenerationRequestError belong here).
    """
    attempts_made = 0

    def _tracked_fn() -> T:
        nonlocal attempts_made
        attempts_made += 1
        return fn()

    retrying_fn = retry(
        retry=retry_if_exception_type(retryable_exceptions),
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=min_wait_seconds, max=max_wait_seconds),
        reraise=True,
    )(_tracked_fn)

    try:
        result = retrying_fn()
        verdict = GuardrailVerdict(
            stage=GuardrailStage.SERVICE_FAILURE,
            check_name="retry_wrapper",
            passed=True,
            action=GuardrailAction.ALLOW,
            reason=f"{operation_name} succeeded after {attempts_made} attempt(s).",
            details={"attempts": attempts_made, "max_attempts": max_attempts},
        )
        return result, verdict
    except retryable_exceptions as exc:
        logger.warning(
            "%s failed after %d/%d attempts: %r", operation_name, attempts_made, max_attempts, exc
        )
        if fallback is not None:
            fallback_result = fallback()
            verdict = GuardrailVerdict(
                stage=GuardrailStage.SERVICE_FAILURE,
                check_name="retry_wrapper",
                passed=False,
                action=GuardrailAction.FALLBACK,
                reason=(
                    f"{operation_name} failed after {attempts_made} attempt(s) ({exc!r}); "
                    "fell back to the configured fallback."
                ),
                details={"attempts": attempts_made, "max_attempts": max_attempts, "error": repr(exc)},
            )
            return fallback_result, verdict
        raise ServiceFailureError(
            f"{operation_name} failed after {attempts_made}/{max_attempts} attempts, no fallback configured: {exc!r}"
        ) from exc
