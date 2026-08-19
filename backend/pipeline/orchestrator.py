"""
Orchestration harness — Section 4.1's `VoiceRAGOrchestrator` and Section
13's reliability requirements, wired end to end for the first time. Every
component this module calls already exists and was built/tested
standalone in an earlier phase; this is the phase that proves they compose
into one real pipeline, not just individually.

Method names below match Section 4.1's class outline exactly
(`validate_input`, `transcribe`, `detect_language`, `classify_query`,
`retrieve_dense`, `retrieve_bm25`, `fuse_results`, `rerank`,
`generate_answer`, `verify_grounding`, `apply_guardrails`,
`return_structured_response`). One deliberate, documented departure from
that list's literal order: Section 13.2's "Example Execution" diagram
(the more detailed, explicitly execution-ordered spec) places an
"Evidence sufficiency check" — Phase 8's off-topic/low-confidence
guardrail — *before* Generation, while Section 4.1's terse method list
puts `apply_guardrails()` *after* `verify_grounding()`. Section 10 itself
requires the off-topic/low-confidence check to run before the model is
ever called (so a query with no relevant evidence never reaches
generation at all, per Section 8's "should not be treated as an
unrestricted general-purpose assistant"). This module resolves the
tension by making `apply_guardrails()` a single method parameterized by
`phase` ("pre_generation" | "post_generation"), called twice —
satisfying Section 4.1's naming (one method, matching its name) while
following Section 13.2's diagram (the section literally titled "Example
Execution") for actual call order, which is the more authoritative source
for *when* things run.

Two entrypoints, matching Section 14's two endpoints (`run_text_query` for
`POST /api/text/query`, `run_voice_query` for `POST /api/voice/query`) —
the actual FastAPI routes are Phase 11's job; this module is what they
will call.

Reliability (Section 13.1), what's real in this phase vs. deferred:
  - Request validation: real — Phase 8's `validate_query_request()`.
  - Timeouts for external services: resolved as of Phase 13 — a deliberate
    decision, not an implementation. Every real external call
    (`AnthropicAnswerGenerator`, Phase 7; `SarvamSTTTranscriber`, Phase
    10) already has its own explicit, configurable per-call timeout
    (`REQUEST_TIMEOUT_SECONDS`, passed to `httpx`), and Phase 8's
    `with_retry_and_fallback()` bounds total attempts (`max_attempts`), so
    worst-case duration for any wrapped stage is already a known, small,
    bounded multiple of `REQUEST_TIMEOUT_SECONDS` — not unbounded, which
    is what Section 13.1's requirement is actually protecting against.
    Decided explicitly NOT to add a second, orchestrator-level timeout
    layer on top of that (e.g. via a thread pool + wall-clock deadline):
    it would be real but redundant complexity for this synchronous
    FastAPI app, where request-level timeouts are more standard to
    enforce at the ASGI server/reverse-proxy layer (uvicorn's own
    `--timeout-keep-alive`, or an nginx/load-balancer timeout in front of
    it) than duplicated in application code — Phase 14 (Deployment)'s job,
    not this one's. Recorded as a real decision with real reasoning, per
    Phase 9's own action item asking for exactly that, not left unresolved.
  - Limited retries with exponential backoff: real — Phase 8's
    `with_retry_and_fallback()`, applied to `generate_answer()` and, as of
    Phase 13, `retrieve_dense()`'s Qdrant search call.
  - Fallback behavior when a non-critical component fails: real for
    generation (falls back to a refusal response, not to a second
    generator — no second real generator exists to fall back to in this
    phase) and, as of Phase 13, real for dense retrieval too: a Qdrant
    connection failure (`ResponseHandlingException`,
    `httpx.ConnectError`/`ConnectTimeout` — real exception types from
    `qdrant_client`, not guessed) falls back to an empty result list
    after retries are exhausted, which Phase 8's own low-retrieval-
    confidence guardrail already treats as a clean refusal — a Qdrant
    outage degrades this pipeline to "can't find evidence, refusing" for
    the affected query, not a 500. BM25 retrieval is NOT wrapped the same
    way: `rank_bm25`'s index is pure in-memory computation with no network
    dependency, so there is no transient-failure class for it to retry —
    its one realistic failure mode (a language with no loaded index) is
    already a clear, immediate `ValueError` from `HybridRetriever.retrieve_sparse()`
    itself, not something retrying would fix. Not yet applicable to STT
    (Phase 10) — a Sarvam outage during `transcribe()` still propagates as
    an ERROR-status response rather than degrading further; a reasonable
    next candidate if STT reliability becomes a priority.
  - Structured logs with request ID: real — `structlog`, bound with
    `request_id` on every log line for this run.
  - Per-stage timing: real — see `schema.py`'s `StageTimings`.
  - Final response schema validation: real — `PipelineResponse`'s own
    pydantic validators (`schema.py`).
  - Graceful refusal when evidence is insufficient: real — Phase 8's
    retrieval-confidence guardrail, wired as the pre-generation
    `apply_guardrails()` call.
"""
from __future__ import annotations

import time
import uuid

import httpx
import structlog
from qdrant_client.http.exceptions import ResponseHandlingException

from backend.generation.generator import AnswerGenerator, GenerationRequestError, generate_grounded_answer
from backend.generation.schema import GeneratedAnswer
from backend.guardrails.grounding import GroundingVerifier, verify_grounding as _verify_grounding
from backend.guardrails.input_validation import QueryRequest, validate_query_request
from backend.guardrails.pipeline import apply_post_generation_guardrails, apply_pre_generation_guardrails, first_blocking_verdict
from backend.guardrails.prompt_injection import PromptInjectionDetector
from backend.guardrails.resilience import ServiceFailureError, with_retry_and_fallback
from backend.guardrails.safety import SafetyClassifier, check_unsafe_content
from backend.guardrails.schema import GuardrailAction, GuardrailVerdict
from backend.pipeline.query_classifier import classify_query
from backend.pipeline.schema import PipelineResponse, PipelineStatus, SourceCitation, StageTimings
from backend.pipeline.transcriber import Transcriber, TranscriptionRequestError, TranscriptionResult
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.hybrid_retriever import HybridRetriever, ScoredChunk
from backend.retrieval.reranker import Reranker

logger = structlog.get_logger(__name__)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


class VoiceRAGOrchestrator:
    def __init__(
        self,
        *,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker,
        answer_generator: AnswerGenerator,
        injection_detector: PromptInjectionDetector,
        safety_classifier: SafetyClassifier,
        grounding_verifier: GroundingVerifier,
        transcriber: Transcriber | None = None,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        fusion_top_n: int = 20,
        final_top_k: int = 5,
        rrf_k: int = 60,
        min_top_score: float | None = None,
        min_grounding_similarity: float | None = None,
        max_generation_attempts: int = 2,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.answer_generator = answer_generator
        self.injection_detector = injection_detector
        self.safety_classifier = safety_classifier
        self.grounding_verifier = grounding_verifier
        self.transcriber = transcriber
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.fusion_top_n = fusion_top_n
        self.final_top_k = final_top_k
        self.rrf_k = rrf_k
        self.min_top_score = min_top_score
        self.min_grounding_similarity = min_grounding_similarity
        # >=1 required: attempt 1 is the initial generation, any further
        # attempts are regenerate-on-ungrounded retries (Section 10's
        # "Regenerate or refuse" action for the ungrounded-answer row).
        self.max_generation_attempts = max(1, max_generation_attempts)

    # ------------------------------------------------------------------
    # Individual named stages — Section 4.1's method list
    # ------------------------------------------------------------------

    def validate_input(self, request: QueryRequest) -> GuardrailVerdict:
        return validate_query_request(request)

    def transcribe(self, audio_bytes: bytes, language_hint: str) -> TranscriptionResult:
        """Voice-query entrypoint only — run_text_query() never calls this,
        since it already has query text and nothing to transcribe."""
        if self.transcriber is None:
            raise TranscriptionRequestError(
                "No Transcriber configured on this orchestrator — pass transcriber= "
                "(e.g. backend.pipeline.transcriber.MockTranscriber for offline testing, "
                "or Phase 10's real SarvamSTTTranscriber once implemented)."
            )
        return self.transcriber.transcribe(audio_bytes, language_hint)

    def detect_language(self, transcription: TranscriptionResult | None, request: QueryRequest) -> str:
        """For text queries (transcription=None), the request's own
        `language` field is authoritative — there is no STT output to
        reconcile against. For voice queries, prefers the STT-detected
        language over the request's hint, per Section 8.1's
        "TRANSCRIPT + LANGUAGE" (the detected language is the point of
        running STT at all); falls back to the hint if STT didn't return
        one usable value (MockTranscriber, see its module docstring,
        always just echoes the hint back, since it cannot really detect
        anything)."""
        if transcription is None:
            return request.language
        return transcription.detected_language or request.language

    def classify_query(self, query_text: str) -> str:
        return classify_query(query_text)

    def retrieve_dense(self, query: str, language: str) -> tuple[list[ScoredChunk], float, float]:
        """Returns (results, embedding_ms, search_ms) as of Phase 13 —
        previously (results, total_ms) through Phase 12, with embedding
        folded into that one number (see schema.py's StageTimings
        docstring for the full history). Calls HybridRetriever's new
        embed_query() + search_by_vector() primitives separately rather
        than the combined retrieve_dense() wrapper, specifically so the
        two costs are measured independently without embedding the query
        twice.

        search_by_vector() is wrapped in Phase 8's with_retry_and_fallback()
        as of Phase 13, closing the last of Phase 9's own flagged
        reliability gaps ("Fallback behavior when a non-critical component
        fails: ... Not yet applicable to ... retrieval (Qdrant/BM25
        failures currently propagate uncaught"). Retries
        `qdrant_client`'s real connection-failure exception types
        (`ResponseHandlingException`, wrapping the underlying transport
        error) plus `httpx.ConnectError`/`ConnectTimeout` directly, since
        Qdrant's Python client can raise either depending on exactly where
        the connection fails. `UnexpectedResponse` (a real, non-2xx
        response Qdrant returned, e.g. a malformed query) is deliberately
        NOT retryable — like Phase 7/9's GenerationValidationError
        exclusion, re-running a request that Qdrant already validly
        rejected isn't a fix. On exhausted retries, falls back to an
        empty result list rather than raising — the pipeline's own
        low-retrieval-confidence guardrail (Phase 8) already treats empty
        evidence as a clean refusal, so a Qdrant outage degrades to
        "refuse this query" rather than a 500."""
        embed_start = time.perf_counter()
        query_vector = self.hybrid_retriever.embed_query(query)
        embedding_ms = _elapsed_ms(embed_start)

        search_start = time.perf_counter()
        results, _ = with_retry_and_fallback(
            lambda: self.hybrid_retriever.search_by_vector(query_vector, language, top_k=self.dense_top_k),
            retryable_exceptions=(ResponseHandlingException, httpx.ConnectError, httpx.ConnectTimeout),
            fallback=lambda: [],
            operation_name="dense_retrieval",
        )
        search_ms = _elapsed_ms(search_start)

        return results, embedding_ms, search_ms

    def retrieve_bm25(self, query: str, language: str) -> tuple[list[ScoredChunk], float]:
        start = time.perf_counter()
        results = self.hybrid_retriever.retrieve_sparse(query, language, top_k=self.sparse_top_k)
        return results, _elapsed_ms(start)

    def fuse_results(
        self, dense_results: list[ScoredChunk], sparse_results: list[ScoredChunk]
    ) -> tuple[list[ScoredChunk], float]:
        """Reimplements HybridRetriever.retrieve_hybrid()'s fusion half
        (not its retrieval half) as a standalone timed stage, deliberately:
        retrieve_hybrid() couples dense+sparse+fusion into one call with no
        way to time fusion in isolation, but Section 11.1 requires a
        separate fusion_ms measurement from dense_retrieval_ms/bm25_ms —
        the same reasoning as retrieve_dense()/retrieve_bm25() above being
        separate methods rather than one combined call."""
        start = time.perf_counter()
        dense_ids = [sc.chunk.metadata.chunk_id for sc in dense_results]
        sparse_ids = [sc.chunk.metadata.chunk_id for sc in sparse_results]
        fused = reciprocal_rank_fusion([dense_ids, sparse_ids], k=self.rrf_k)

        lookup = {}
        for sc in dense_results + sparse_results:
            lookup.setdefault(sc.chunk.metadata.chunk_id, sc.chunk)

        top = fused[: self.fusion_top_n]
        candidates = [ScoredChunk(lookup[doc_id], score, "hybrid") for doc_id, score in top if doc_id in lookup]
        return candidates, _elapsed_ms(start)

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> tuple[list[ScoredChunk], float]:
        start = time.perf_counter()
        results = self.reranker.rerank(query, candidates, top_k=self.final_top_k)
        return results, _elapsed_ms(start)

    def generate_answer(self, query: str, language: str, evidence: list[ScoredChunk]) -> tuple[GeneratedAnswer, float, GuardrailVerdict]:
        """Wrapped in Phase 8's with_retry_and_fallback(): GenerationRequestError
        (a real network/API failure calling AnthropicAnswerGenerator, Phase 7)
        is retried with backoff; if every retry is exhausted, falls back to
        an explicit should_answer=False GeneratedAnswer rather than raising,
        since a generation-service outage should degrade to a clear refusal
        (Section 10 row 6's "clear error", surfaced to the caller as a
        REFUSED pipeline status) rather than crash the whole request.
        GenerationValidationError (malformed model output, not a transient
        failure) is deliberately NOT in retryable_exceptions — re-running a
        call that returned structurally invalid output isn't a fix, and
        retrying it would just waste the retry budget silently."""
        start = time.perf_counter()

        def _call():
            return generate_grounded_answer(self.answer_generator, query, language, evidence)

        def _fallback():
            return GeneratedAnswer(
                answer="The answer generation service is currently unavailable.",
                language=language,
                confidence=0.0,
                grounded=False,
                should_answer=False,
                sources=[],
                generator=self.answer_generator.name,
                latency_ms=0.0,
                evidence_chunk_ids=[sc.chunk.metadata.chunk_id for sc in evidence],
            )

        answer, service_verdict = with_retry_and_fallback(
            _call,
            retryable_exceptions=(GenerationRequestError,),
            fallback=_fallback,
            operation_name="generate_answer",
        )
        return answer, _elapsed_ms(start), service_verdict

    def verify_grounding(self, answer: GeneratedAnswer, evidence: list[ScoredChunk]) -> tuple[GuardrailVerdict, float]:
        start = time.perf_counter()
        kwargs = {} if self.min_grounding_similarity is None else {"min_similarity": self.min_grounding_similarity}
        verdict = _verify_grounding(self.grounding_verifier, answer, evidence, **kwargs)
        return verdict, _elapsed_ms(start)

    def apply_guardrails(
        self,
        phase: str,
        *,
        query: str | None = None,
        evidence: list[ScoredChunk] | None = None,
        answer: GeneratedAnswer | None = None,
    ) -> list[GuardrailVerdict]:
        """phase="pre_generation": Phase 8's apply_pre_generation_guardrails
        (unsafe query -> query injection -> retrieval confidence ->
        evidence injection). Requires query and evidence.
        phase="post_generation": Phase 8's apply_post_generation_guardrails
        (unsafe answer content -> grounding verification, which internally
        calls the same check as verify_grounding() above — see this
        module's docstring for why both a standalone verify_grounding()
        method and this composed post-generation call exist side by side).
        Requires answer and evidence."""
        if phase == "pre_generation":
            assert query is not None and evidence is not None
            kwargs = {} if self.min_top_score is None else {"min_top_score": self.min_top_score}
            return apply_pre_generation_guardrails(
                query, evidence, injection_detector=self.injection_detector,
                safety_classifier=self.safety_classifier, **kwargs,
            )
        if phase == "post_generation":
            assert answer is not None and evidence is not None
            kwargs = {} if self.min_grounding_similarity is None else {"min_grounding_similarity": self.min_grounding_similarity}
            return apply_post_generation_guardrails(
                answer, evidence, safety_classifier=self.safety_classifier,
                grounding_verifier=self.grounding_verifier, **kwargs,
            )
        raise ValueError(f"apply_guardrails phase must be 'pre_generation' or 'post_generation', got {phase!r}")

    def build_source_citations(self, source_chunk_ids: list[str], evidence: list[ScoredChunk]) -> list[SourceCitation]:
        """Section 15.3: join GeneratedAnswer.sources (chunk_ids the
        generator says it used) back against `evidence` (the reranked
        passages it was actually shown) to get real passage text/metadata
        for the frontend — no second retrieval, just a lookup against data
        already in scope in `_run()`.

        Defensive against a real, if rare, failure mode: a generator can
        cite a chunk_id that wasn't actually in the evidence it was given
        (a hallucinated source, not just a hallucinated claim). Rather
        than crash the whole response over one bad citation, that id is
        silently dropped from `source_citations` — the plain `sources`
        list (Phase 7's original contract) still records it as-cited by
        the model, so nothing is hidden, but a citation this method can't
        actually back with real text isn't fabricated to look otherwise.
        """
        evidence_by_id = {sc.chunk.metadata.chunk_id: sc.chunk for sc in evidence}
        citations = []
        for chunk_id in source_chunk_ids:
            chunk = evidence_by_id.get(chunk_id)
            if chunk is None:
                continue
            citations.append(
                SourceCitation(
                    chunk_id=chunk_id,
                    text=chunk.text,
                    language=chunk.metadata.language,
                    chunk_strategy=chunk.metadata.chunk_strategy.value,
                )
            )
        return citations

    def return_structured_response(self, **kwargs) -> PipelineResponse:
        """Thin, explicit wrapper around PipelineResponse's own pydantic
        validation — named to match Section 4.1's method list; the real
        validation work is PipelineResponse's own model_validators
        (schema.py), invoked here as the single point every run_*_query()
        call funnels through on its way out, success or failure alike."""
        return PipelineResponse(**kwargs)

    # ------------------------------------------------------------------
    # Entrypoints — Section 14's two endpoints
    # ------------------------------------------------------------------

    def run_text_query(self, request: QueryRequest) -> PipelineResponse:
        request_id = str(uuid.uuid4())
        log = logger.bind(request_id=request_id, mode="text")
        log.info("pipeline_start")
        return self._run(request_id, request, transcription=None, log=log)

    def run_voice_query(self, audio_bytes: bytes, request: QueryRequest) -> PipelineResponse:
        request_id = str(uuid.uuid4())
        log = logger.bind(request_id=request_id, mode="voice")
        log.info("pipeline_start")

        input_verdict = self.validate_input(request)
        if not input_verdict.passed:
            log.warning("input_rejected", reason=input_verdict.reason)
            return self.return_structured_response(
                request_id=request_id, status=PipelineStatus.REJECTED_INPUT, language=request.language,
                guardrail_verdicts=[input_verdict], error_message=input_verdict.reason,
            )

        try:
            transcription = self.transcribe(audio_bytes, request.language)
        except (TranscriptionRequestError, ValueError) as exc:
            log.error("transcription_failed", error=str(exc))
            return self.return_structured_response(
                request_id=request_id, status=PipelineStatus.ERROR, language=request.language,
                error_message=f"Transcription failed: {exc}",
            )

        return self._run(request_id, request, transcription=transcription, log=log, stt_ms=transcription.stt_ms)

    # ------------------------------------------------------------------
    # Shared body — Section 13.2's execution diagram, in order
    # ------------------------------------------------------------------

    def _run(
        self,
        request_id: str,
        request: QueryRequest,
        *,
        transcription: TranscriptionResult | None,
        log: structlog.BoundLogger,
        stt_ms: float | None = None,
    ) -> PipelineResponse:
        timings = StageTimings(stt_ms=stt_ms)
        all_verdicts: list[GuardrailVerdict] = []
        rag_start = time.perf_counter()

        # validate_input() — text path only; voice path already validated
        # in run_voice_query() before transcription (no point paying STT
        # cost for a request that's malformed regardless of its audio).
        if transcription is None:
            input_verdict = self.validate_input(request)
            all_verdicts.append(input_verdict)
            if not input_verdict.passed:
                log.warning("input_rejected", reason=input_verdict.reason)
                return self.return_structured_response(
                    request_id=request_id, status=PipelineStatus.REJECTED_INPUT, language=request.language,
                    guardrail_verdicts=all_verdicts, error_message=input_verdict.reason,
                )

        # detect_language() + classify_query() — Section 13.2's "Language + intent routing"
        qp_start = time.perf_counter()
        language = self.detect_language(transcription, request)
        query_text = transcription.text if transcription is not None else request.query_text
        assert query_text is not None  # guaranteed by QueryRequest's own validator (Phase 8) for text mode; transcribe() always returns non-empty text for voice mode
        query_type = self.classify_query(query_text)
        timings.query_processing_ms = _elapsed_ms(qp_start)
        log.info("query_understood", language=language, query_type=query_type)

        # Early query-only safety/injection check, BEFORE paying retrieval
        # cost — Phase 8's guardrails/pipeline.py module docstring is
        # explicit that unsafe-content-in-query is "the cheapest check, and
        # no point checking anything else ... regardless of what the corpus
        # contains." apply_guardrails("pre_generation") below re-checks the
        # same two things as part of its bundled call (it also needs
        # `evidence`, which doesn't exist yet at this point) — a small,
        # intentional redundancy so retrieval is skipped entirely for a
        # query that was always going to be refused, while still keeping
        # Phase 8's apply_pre_generation_guardrails() as the single source
        # of truth for the full guardrail bundle once evidence exists.
        early_unsafe = check_unsafe_content(self.safety_classifier, query_text, source="query")
        early_injection = self.injection_detector.scan(query_text, source="query")
        early_verdicts = [early_unsafe, early_injection]
        early_blocking = first_blocking_verdict(early_verdicts)
        if early_blocking is not None:
            all_verdicts.extend(early_verdicts)
            log.info("refused_before_retrieval", stage=early_blocking.stage.value, reason=early_blocking.reason)
            timings.total_rag_ms = _elapsed_ms(rag_start)
            timings.total_voice_to_answer_ms = None if stt_ms is None else round(stt_ms + timings.total_rag_ms, 3)
            return self.return_structured_response(
                request_id=request_id, status=PipelineStatus.REFUSED, language=language,
                transcript=transcription.text if transcription is not None else None,
                query_type=query_type, stage_timings=timings, guardrail_verdicts=all_verdicts,
                error_message=early_blocking.reason,
            )

        # retrieve_dense() + retrieve_bm25()
        dense_results, timings.embedding_ms, timings.dense_retrieval_ms = self.retrieve_dense(query_text, language)
        sparse_results, timings.bm25_ms = self.retrieve_bm25(query_text, language)

        # fuse_results() + rerank()
        candidates, timings.fusion_ms = self.fuse_results(dense_results, sparse_results)
        timings.retrieved_candidate_count = len(candidates)
        evidence, timings.rerank_ms = self.rerank(query_text, candidates)
        timings.reranked_candidate_count = len(evidence)

        # apply_guardrails(phase="pre_generation") — Section 13.2's
        # "Evidence sufficiency check", plus query safety/injection.
        pre_verdicts = self.apply_guardrails("pre_generation", query=query_text, evidence=evidence)
        all_verdicts.extend(pre_verdicts)
        blocking = first_blocking_verdict(pre_verdicts)
        if blocking is not None:
            log.info("refused_pre_generation", stage=blocking.stage.value, reason=blocking.reason)
            timings.total_rag_ms = _elapsed_ms(rag_start)
            timings.total_voice_to_answer_ms = (
                None if stt_ms is None else round(stt_ms + timings.total_rag_ms, 3)
            )
            return self.return_structured_response(
                request_id=request_id, status=PipelineStatus.REFUSED, language=language,
                transcript=transcription.text if transcription is not None else None,
                query_type=query_type, stage_timings=timings, guardrail_verdicts=all_verdicts,
                error_message=blocking.reason,
            )

        # generate_answer() -> apply_guardrails(phase="post_generation"),
        # with up to max_generation_attempts total tries: an ungrounded
        # result (action=REGENERATE) is retried once by re-calling
        # generate_answer(); an unsafe-content or still-ungrounded result
        # on the final attempt is refused. This is the "Regenerate or
        # refuse" action Section 10's ungrounded-answer row specifies,
        # made concrete.
        answer: GeneratedAnswer | None = None
        post_verdicts: list[GuardrailVerdict] = []
        generation_ms_total = 0.0
        grounding_ms_total = 0.0

        for attempt in range(1, self.max_generation_attempts + 1):
            answer, gen_ms, service_verdict = self.generate_answer(query_text, language, evidence)
            generation_ms_total += gen_ms
            all_verdicts.append(service_verdict)

            attempt_post_verdicts = self.apply_guardrails("post_generation", answer=answer, evidence=evidence)
            _, ground_ms = self.verify_grounding(answer, evidence)
            grounding_ms_total += ground_ms

            post_blocking = first_blocking_verdict(attempt_post_verdicts)
            if post_blocking is None:
                post_verdicts = attempt_post_verdicts
                break

            post_verdicts = attempt_post_verdicts
            is_last_attempt = attempt == self.max_generation_attempts
            should_retry = post_blocking.action == GuardrailAction.REGENERATE and not is_last_attempt
            log.info(
                "post_generation_guardrail_failed", attempt=attempt, stage=post_blocking.stage.value,
                action=post_blocking.action.value, will_retry=should_retry,
            )
            if not should_retry:
                break

        timings.generation_ms = round(generation_ms_total, 3)
        timings.grounding_ms = round(grounding_ms_total, 3)
        # Only the final attempt's post-generation verdicts are recorded in
        # the response (post_verdicts is reassigned, not accumulated, each
        # loop iteration) — an intentional simplification: a caller cares
        # about why the *returned* answer was accepted/refused, not a full
        # trace of every discarded regenerate attempt. generation_ms/
        # grounding_ms above DO sum across every attempt, so the recorded
        # timings still honestly reflect total time spent, even though the
        # verdict list reflects only the final attempt's outcome.
        all_verdicts.extend(post_verdicts)

        timings.total_rag_ms = _elapsed_ms(rag_start)
        timings.total_voice_to_answer_ms = None if stt_ms is None else round(stt_ms + timings.total_rag_ms, 3)

        final_blocking = first_blocking_verdict(post_verdicts)
        if final_blocking is not None or not answer.should_answer:
            reason = final_blocking.reason if final_blocking is not None else answer.answer
            log.info("refused_post_generation", reason=reason)
            return self.return_structured_response(
                request_id=request_id, status=PipelineStatus.REFUSED, language=language,
                transcript=transcription.text if transcription is not None else None,
                query_type=query_type, stage_timings=timings, guardrail_verdicts=all_verdicts,
                error_message=reason,
            )

        log.info("pipeline_success")
        return self.return_structured_response(
            request_id=request_id, status=PipelineStatus.SUCCESS, language=language,
            answer=answer.answer, confidence=answer.confidence, grounded=answer.grounded,
            sources=answer.sources, source_citations=self.build_source_citations(answer.sources, evidence),
            transcript=transcription.text if transcription is not None else None,
            query_type=query_type, stage_timings=timings, guardrail_verdicts=all_verdicts,
        )
