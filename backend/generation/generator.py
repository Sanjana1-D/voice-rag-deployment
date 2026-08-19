"""
Grounded answer generation (Phase 7, Section 9):
  "The answer generator receives only the retrieved evidence plus a strict
  instruction to answer from that evidence. It should not be treated as an
  unrestricted general-purpose assistant."

Same real/offline-dev pattern as embeddings.py (Phase 3) and reranker.py
(Phase 6): one `AnswerGenerator` interface, a real implementation and an
offline dev stand-in.

  - AnthropicAnswerGenerator: the real thing. Calls the Anthropic Messages
    API directly over httpx (already a hard dependency for the future
    Sarvam client — see requirements.txt's "HTTP client (Sarvam, LLM
    providers)" comment), asking for the Section 9.1 JSON contract as the
    entire response body, then validates it against GeneratedAnswer.
    Section 5's NOTE says the generation model "should be finalized after
    measuring quality, latency, language support, and deployment
    constraints" — the default model here (a current low-latency Claude
    model) is a placeholder consistent with that NOTE, not a final choice;
    Phase 13 (Optimization) is where that benchmark-and-decide step
    belongs. Needs LLM_API_KEY (or ANTHROPIC_API_KEY) set. Unlike Phase 3/6
    (where huggingface.co itself is unreachable from this sandbox),
    api.anthropic.com *is* reachable here — see PROGRESS.md for what was
    actually verified in this sandbox (a real request reaching the real
    endpoint) versus what still needs a real key to confirm (actual answer
    quality).

  - ExtractiveTemplateGenerator: dependency-free offline stand-in. It is
    NOT an LLM and does not generate language: it returns the single
    highest-scoring evidence chunk's text verbatim as the "answer" when
    that chunk's score clears a threshold, and a templated refusal
    otherwise. This is enough to exercise the Section 9.1 contract, the
    sources/grounding integrity checks in schema.py, and every downstream
    consumer of GeneratedAnswer end to end in this sandbox — but it proves
    nothing about real generation quality, fluency, multi-passage
    synthesis, or the model's ability to honestly self-report "grounded"/
    "confidence". Tagged "extractive_dev".

Swap generators via get_answer_generator(name) — nothing downstream should
import a concrete class directly.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import time
from abc import ABC, abstractmethod

import httpx

from backend.generation.prompt import SYSTEM_PROMPT, build_user_prompt
from backend.generation.schema import GeneratedAnswer
from backend.retrieval.hybrid_retriever import ScoredChunk

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


class GenerationRequestError(Exception):
    """Network/API-level failure calling a real LLM backend (timeout, non-2xx, connection error)."""


class GenerationValidationError(Exception):
    """The generator's output failed JSON parsing, schema validation, or the
    sources/grounding integrity checks in schema.py. Per Section 9.1: "the
    model response is validated rather than treated as arbitrary text" —
    this is raised rather than silently patched, so Phase 9's orchestrator
    can decide whether to retry, fall back, or refuse."""


class AnswerGenerator(ABC):
    name: str

    @abstractmethod
    def generate(self, query: str, language: str, evidence: list[ScoredChunk]) -> GeneratedAnswer:
        """`evidence` is guaranteed non-empty here — the empty-evidence case
        is handled once, centrally, by generate_grounded_answer() below, so
        individual implementations don't each have to special-case it (and,
        for a real LLM-backed generator, so no billed API call is ever made
        with nothing to answer from)."""
        raise NotImplementedError


def _parse_and_validate(
    raw_text: str,
    evidence: list[ScoredChunk],
    generator_name: str,
    latency_ms: float,
) -> GeneratedAnswer:
    cleaned = _JSON_FENCE_RE.sub("", raw_text.strip()).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GenerationValidationError(
            f"{generator_name} output was not valid JSON: {exc}. Raw output: {raw_text!r}"
        ) from exc

    if not isinstance(data, dict):
        raise GenerationValidationError(f"{generator_name} output JSON was not an object: {raw_text!r}")

    # generator/latency_ms/evidence_chunk_ids are provenance we attach
    # ourselves, not part of what the model is asked to produce (see
    # prompt.py's SYSTEM_PROMPT) — always set from real values here rather
    # than trusting anything the model happened to include under these keys.
    data["generator"] = generator_name
    data["latency_ms"] = round(latency_ms, 3)
    data["evidence_chunk_ids"] = [sc.chunk.metadata.chunk_id for sc in evidence]

    try:
        return GeneratedAnswer(**data)
    except Exception as exc:  # pydantic.ValidationError, or a missing/mistyped field
        raise GenerationValidationError(f"{generator_name} output failed schema validation: {exc}") from exc


class AnthropicAnswerGenerator(AnswerGenerator):
    """Real implementation. See module docstring for what's been verified
    in this sandbox versus what still needs a real API key to confirm.

    As of Phase 13: accepts an injectable `httpx.Client` (real one by
    default) instead of calling the module-level `httpx.post()` shortcut
    this class used through Phase 12. That shortcut has no way to accept
    an injected transport, so this class's actual HTTP-call code path had
    never had an automated test — only a one-off manual live-call check
    during Phase 7's own build (this sandbox can reach api.anthropic.com,
    so that check was real, just not repeatable/automated). Phase 10's
    `SarvamSTTTranscriber` was built with an injectable client from the
    start specifically so `httpx.MockTransport` could stand in for the
    network in tests; Phase 10's own PROGRESS.md write-up flagged this
    inconsistency and listed normalizing this class onto the same pattern
    as a follow-up action item. This is that follow-up: see
    `tests/test_generation.py::TestAnthropicAnswerGeneratorHttp` for the
    request-building/response-parsing tests this change makes possible,
    the same class of coverage `tests/test_transcriber.py` already had for
    Sarvam since Phase 10."""

    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1/messages",
        timeout_seconds: float | None = None,
        max_tokens: int = 1024,
        client: httpx.Client | None = None,
    ) -> None:
        resolved_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise SystemExit(
                "AnthropicAnswerGenerator needs an API key: set LLM_API_KEY (or ANTHROPIC_API_KEY) in .env."
            )
        self._api_key = resolved_key
        self.model = model
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds or float(os.environ.get("REQUEST_TIMEOUT_SECONDS", 8))
        self.max_tokens = max_tokens
        self._client = client or httpx.Client()
        self.name = f"anthropic:{model}"

    def generate(self, query: str, language: str, evidence: list[ScoredChunk]) -> GeneratedAnswer:
        user_prompt = build_user_prompt(query, language, evidence)
        start = time.perf_counter()
        try:
            response = self._client.post(
                self.base_url,
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": self.max_tokens,
                    "system": SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise GenerationRequestError(
                f"{self.name} request failed: HTTP {exc.response.status_code} - {exc.response.text[:500]}"
            ) from exc
        except httpx.RequestError as exc:
            raise GenerationRequestError(f"{self.name} request failed: {exc!r}") from exc

        latency_ms = (time.perf_counter() - start) * 1000
        payload = response.json()
        raw_text = "".join(
            block.get("text", "") for block in payload.get("content", []) if block.get("type") == "text"
        )
        return _parse_and_validate(raw_text, evidence, self.name, latency_ms)


class ExtractiveTemplateGenerator(AnswerGenerator):
    """Offline dev stand-in. See module docstring for what this does and
    does NOT capture relative to a real LLM generator.

    should_answer_threshold is a placeholder cutoff on the top evidence
    chunk's retrieval/rerank score, in the same spirit as Section 10.1's
    explicit NOTE for guardrail thresholds generally: "Thresholds for
    retrieval confidence and grounding should be calibrated empirically on
    a validation set rather than chosen arbitrarily." This default has not
    been calibrated against anything — it exists so the should_answer=False
    path is reachable and testable, not as a tuned value.
    """

    def __init__(self, should_answer_threshold: float = 0.05) -> None:
        self.name = "extractive_dev"
        self.should_answer_threshold = should_answer_threshold

    def generate(self, query: str, language: str, evidence: list[ScoredChunk]) -> GeneratedAnswer:
        start = time.perf_counter()
        best = max(evidence, key=lambda sc: sc.score)
        # Reranker/retrieval scores aren't naturally bounded to [0, 1] for
        # every backend (e.g. a real cross-encoder's raw logits) — clipping
        # here is a dev-stand-in approximation for the schema's confidence
        # field, not a calibrated probability.
        confidence = min(1.0, max(0.0, float(best.score)))
        should_answer = confidence >= self.should_answer_threshold
        evidence_ids = [sc.chunk.metadata.chunk_id for sc in evidence]
        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        if should_answer:
            return GeneratedAnswer(
                answer=best.chunk.text,
                language=language,
                confidence=confidence,
                grounded=True,
                should_answer=True,
                sources=[best.chunk.metadata.chunk_id],
                generator=self.name,
                latency_ms=latency_ms,
                evidence_chunk_ids=evidence_ids,
            )
        return GeneratedAnswer(
            answer="The retrieved evidence is too weak to support a confident answer to this question.",
            language=language,
            confidence=confidence,
            grounded=False,
            should_answer=False,
            sources=[],
            generator=self.name,
            latency_ms=latency_ms,
            evidence_chunk_ids=evidence_ids,
        )


def get_answer_generator(name: str = "extractive_dev", **kwargs) -> AnswerGenerator:
    if name == "extractive_dev":
        return ExtractiveTemplateGenerator(**kwargs)
    if name == "anthropic":
        return AnthropicAnswerGenerator(**kwargs)
    raise ValueError(f"Unknown answer generator: {name!r}")


def generate_grounded_answer(
    generator: AnswerGenerator,
    query: str,
    language: str,
    evidence: list[ScoredChunk],
) -> GeneratedAnswer:
    """Section 9 entrypoint: evidence (Phase 6's retrieve_top_evidence
    output) -> generator -> validated GeneratedAnswer.

    Deliberately a free function, not a method on AnswerGenerator — same
    reasoning as Phase 6's retrieve_top_evidence: Phase 9's orchestrator
    owns real end-to-end pipeline wiring (timeouts, retries, guardrails
    around every stage); this is the minimal composition needed to
    exercise Phase 7 on its own, on top of Phase 6's output.

    The empty-evidence case is handled here, once, rather than inside every
    AnswerGenerator implementation: with zero evidence there is nothing to
    answer from, full stop, regardless of which generator is configured —
    so this short-circuits before calling generator.generate() at all,
    which also means no real (billed) LLM call is ever made for a query
    with no retrieved evidence. This is NOT Phase 8's guardrail system (no
    thresholds, no safety/off-topic classification); it is the trivial
    zero-evidence case that Section 9.1's schema has to represent correctly
    no matter what guardrails exist on top of it later.
    """
    if not evidence:
        return GeneratedAnswer(
            answer="No supporting evidence was retrieved for this question.",
            language=language,
            confidence=0.0,
            grounded=False,
            should_answer=False,
            sources=[],
            generator=generator.name,
            latency_ms=0.0,
            evidence_chunk_ids=[],
        )
    return generator.generate(query, language, evidence)


def benchmark_generation_latency(
    generator: AnswerGenerator,
    query: str,
    language: str,
    evidence: list[ScoredChunk],
    repeats: int = 3,
) -> dict:
    """Section 11.1 lists generation_ms as a pipeline stage to instrument;
    mirrors Phase 6's benchmark_reranker_latency. CAUTION: when `generator`
    is a real LLM-backed implementation (e.g. AnthropicAnswerGenerator),
    every repeat is a real, billed network call — keep `repeats` small for
    that case.
    """
    if not evidence:
        raise ValueError("Cannot benchmark generation with an empty evidence list.")

    latencies_ms: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        generator.generate(query, language, evidence)
        latencies_ms.append((time.perf_counter() - start) * 1000)

    sorted_latencies = sorted(latencies_ms)

    def pct(p: float) -> float:
        idx = min(len(sorted_latencies) - 1, int(round(p * (len(sorted_latencies) - 1))))
        return round(sorted_latencies[idx], 3)

    return {
        "generator": generator.name,
        "num_evidence_chunks": len(evidence),
        "repeats": repeats,
        "mean_ms": round(statistics.mean(latencies_ms), 3),
        "p50_ms": pct(0.50),
        "p95_ms": pct(0.95),
        "max_ms": round(max(latencies_ms), 3),
    }
