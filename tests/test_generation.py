"""
Unit tests for Phase 7 — grounded answer generation (Section 9).

Run: pytest tests/test_generation.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.chunking.schema import Chunk, ChunkMetadata, ChunkStrategy, make_chunk_id, make_passage_id  # noqa: E402
from backend.generation.generator import (  # noqa: E402
    AnthropicAnswerGenerator,
    ExtractiveTemplateGenerator,
    GenerationRequestError,
    GenerationValidationError,
    _parse_and_validate,
    benchmark_generation_latency,
    generate_grounded_answer,
    get_answer_generator,
)
from backend.generation.prompt import build_user_prompt  # noqa: E402
from backend.generation.schema import GeneratedAnswer  # noqa: E402
from backend.retrieval.hybrid_retriever import ScoredChunk  # noqa: E402


def make_chunk(text: str, position: int, *, language: str = "hi", query_id: int = 1) -> Chunk:
    passage_id = make_passage_id(language, query_id, position)
    metadata = ChunkMetadata(
        chunk_id=make_chunk_id(passage_id, ChunkStrategy.METADATA_AWARE, 0),
        passage_id=passage_id,
        language=language,
        target_lang="hin_Deva",
        chunk_strategy=ChunkStrategy.METADATA_AWARE,
        chunk_position=0,
        query_id=query_id,
        query_type="DESCRIPTION",
        is_selected_passage=True,
        source_field="Translated_passages",
        char_start=0,
        char_end=len(text),
    )
    return Chunk(metadata=metadata, text=text)


def make_scored_chunk(text: str, position: int, score: float = 0.5) -> ScoredChunk:
    return ScoredChunk(chunk=make_chunk(text, position), score=score, source="reranked")


def base_answer_kwargs(evidence_ids: list[str]) -> dict:
    return dict(
        answer="Ambedkar drafted the Indian constitution.",
        language="en",
        confidence=0.9,
        grounded=True,
        should_answer=True,
        sources=[evidence_ids[0]],
        generator="test_generator",
        evidence_chunk_ids=evidence_ids,
    )


class TestGeneratedAnswerSchema:
    def test_valid_answer_constructs(self):
        sc = make_scored_chunk("The Indian constitution was drafted by Ambedkar.", 0)
        answer = GeneratedAnswer(**base_answer_kwargs([sc.chunk.metadata.chunk_id]))
        assert answer.should_answer is True
        assert answer.sources == [sc.chunk.metadata.chunk_id]

    def test_confidence_out_of_range_rejected(self):
        sc = make_scored_chunk("text", 0)
        kwargs = base_answer_kwargs([sc.chunk.metadata.chunk_id])
        kwargs["confidence"] = 1.5
        with pytest.raises(ValidationError):
            GeneratedAnswer(**kwargs)

    def test_source_not_in_evidence_rejected(self):
        sc = make_scored_chunk("text", 0)
        kwargs = base_answer_kwargs([sc.chunk.metadata.chunk_id])
        kwargs["sources"] = ["some_chunk_id_never_offered_as_evidence"]
        with pytest.raises(ValidationError):
            GeneratedAnswer(**kwargs)

    def test_should_answer_true_requires_nonempty_answer(self):
        sc = make_scored_chunk("text", 0)
        kwargs = base_answer_kwargs([sc.chunk.metadata.chunk_id])
        kwargs["answer"] = ""
        with pytest.raises(ValidationError):
            GeneratedAnswer(**kwargs)

    def test_should_answer_true_requires_nonempty_sources(self):
        sc = make_scored_chunk("text", 0)
        kwargs = base_answer_kwargs([sc.chunk.metadata.chunk_id])
        kwargs["sources"] = []
        with pytest.raises(ValidationError):
            GeneratedAnswer(**kwargs)

    def test_should_answer_false_allows_empty_sources_and_refusal_text(self):
        answer = GeneratedAnswer(
            answer="The knowledge base does not cover this question.",
            language="en",
            confidence=0.1,
            grounded=False,
            should_answer=False,
            sources=[],
            generator="test_generator",
            evidence_chunk_ids=["some_chunk_id"],
        )
        assert answer.should_answer is False
        assert answer.sources == []


class TestPromptBuilder:
    def test_user_prompt_includes_query_and_chunk_ids(self):
        sc = make_scored_chunk("The Indian constitution was drafted by Ambedkar.", 0)
        prompt = build_user_prompt("Who wrote the constitution?", "en", [sc])
        assert "Who wrote the constitution?" in prompt
        assert sc.chunk.metadata.chunk_id in prompt
        assert "Ambedkar" in prompt

    def test_user_prompt_handles_multiple_evidence_chunks(self):
        chunks = [make_scored_chunk(f"passage number {i}", i) for i in range(3)]
        prompt = build_user_prompt("query", "en", chunks)
        for sc in chunks:
            assert sc.chunk.metadata.chunk_id in prompt


class TestParseAndValidate:
    def _evidence(self) -> list[ScoredChunk]:
        return [make_scored_chunk("The Indian constitution was drafted by Ambedkar.", 0)]

    def test_parses_clean_json(self):
        evidence = self._evidence()
        raw = json.dumps(
            {
                "answer": "Ambedkar drafted the constitution.",
                "language": "en",
                "confidence": 0.95,
                "grounded": True,
                "should_answer": True,
                "sources": [evidence[0].chunk.metadata.chunk_id],
            }
        )
        result = _parse_and_validate(raw, evidence, "test_generator", 12.3)
        assert result.should_answer is True
        assert result.generator == "test_generator"
        assert result.latency_ms == 12.3
        assert result.evidence_chunk_ids == [evidence[0].chunk.metadata.chunk_id]

    def test_strips_markdown_json_fence(self):
        evidence = self._evidence()
        body = json.dumps(
            {
                "answer": "Ambedkar drafted the constitution.",
                "language": "en",
                "confidence": 0.9,
                "grounded": True,
                "should_answer": True,
                "sources": [evidence[0].chunk.metadata.chunk_id],
            }
        )
        raw = f"```json\n{body}\n```"
        result = _parse_and_validate(raw, evidence, "test_generator", 1.0)
        assert result.should_answer is True

    def test_malformed_json_raises_generation_validation_error(self):
        evidence = self._evidence()
        with pytest.raises(GenerationValidationError):
            _parse_and_validate("this is not json", evidence, "test_generator", 1.0)

    def test_non_object_json_raises(self):
        evidence = self._evidence()
        with pytest.raises(GenerationValidationError):
            _parse_and_validate("[1, 2, 3]", evidence, "test_generator", 1.0)

    def test_hallucinated_source_raises(self):
        evidence = self._evidence()
        raw = json.dumps(
            {
                "answer": "Ambedkar drafted the constitution.",
                "language": "en",
                "confidence": 0.9,
                "grounded": True,
                "should_answer": True,
                "sources": ["a_chunk_id_that_was_never_offered"],
            }
        )
        with pytest.raises(GenerationValidationError):
            _parse_and_validate(raw, evidence, "test_generator", 1.0)

    def test_missing_required_field_raises(self):
        evidence = self._evidence()
        raw = json.dumps({"answer": "x", "language": "en"})  # missing confidence/grounded/should_answer
        with pytest.raises(GenerationValidationError):
            _parse_and_validate(raw, evidence, "test_generator", 1.0)

    def test_caller_supplied_generator_and_latency_are_not_overridable_by_model_output(self):
        evidence = self._evidence()
        raw = json.dumps(
            {
                "answer": "Ambedkar drafted the constitution.",
                "language": "en",
                "confidence": 0.9,
                "grounded": True,
                "should_answer": True,
                "sources": [evidence[0].chunk.metadata.chunk_id],
                "generator": "attacker_supplied_value",
                "latency_ms": -999,
            }
        )
        result = _parse_and_validate(raw, evidence, "real_generator_name", 42.0)
        assert result.generator == "real_generator_name"
        assert result.latency_ms == 42.0


class TestExtractiveTemplateGenerator:
    def test_high_score_evidence_produces_answer(self):
        generator = ExtractiveTemplateGenerator(should_answer_threshold=0.05)
        evidence = [make_scored_chunk("The Indian constitution was drafted by Ambedkar.", 0, score=0.8)]
        result = generator.generate("Who wrote the constitution?", "en", evidence)
        assert result.should_answer is True
        assert result.grounded is True
        assert "Ambedkar" in result.answer
        assert result.sources == [evidence[0].chunk.metadata.chunk_id]
        assert result.generator == "extractive_dev"

    def test_low_score_evidence_refuses(self):
        generator = ExtractiveTemplateGenerator(should_answer_threshold=0.5)
        evidence = [make_scored_chunk("Bananas are a yellow tropical fruit.", 0, score=0.01)]
        result = generator.generate("Who wrote the constitution?", "en", evidence)
        assert result.should_answer is False
        assert result.grounded is False
        assert result.sources == []

    def test_picks_highest_scoring_chunk_among_several(self):
        generator = ExtractiveTemplateGenerator(should_answer_threshold=0.05)
        evidence = [
            make_scored_chunk("low relevance passage", 0, score=0.1),
            make_scored_chunk("the best matching passage about Ambedkar", 1, score=0.9),
            make_scored_chunk("another low relevance passage", 2, score=0.2),
        ]
        result = generator.generate("query", "en", evidence)
        assert "Ambedkar" in result.answer

    def test_confidence_is_clipped_to_unit_range(self):
        generator = ExtractiveTemplateGenerator(should_answer_threshold=0.05)
        evidence = [make_scored_chunk("some passage text", 0, score=5.0)]
        result = generator.generate("query", "en", evidence)
        assert 0.0 <= result.confidence <= 1.0

    def test_evidence_chunk_ids_reflects_full_candidate_set(self):
        generator = ExtractiveTemplateGenerator(should_answer_threshold=0.05)
        evidence = [make_scored_chunk(f"passage {i}", i, score=0.3) for i in range(4)]
        result = generator.generate("query", "en", evidence)
        assert set(result.evidence_chunk_ids) == {sc.chunk.metadata.chunk_id for sc in evidence}


class TestGetAnswerGenerator:
    def test_factory_returns_extractive_dev(self):
        generator = get_answer_generator("extractive_dev")
        assert isinstance(generator, ExtractiveTemplateGenerator)

    def test_factory_rejects_unknown_generator(self):
        with pytest.raises(ValueError):
            get_answer_generator("not_a_real_generator")

    def test_anthropic_generator_requires_api_key(self, monkeypatch):
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        with pytest.raises(SystemExit):
            AnthropicAnswerGenerator()


class TestAnthropicAnswerGeneratorHttp:
    """Phase 13: request-building/response-parsing tests made possible by
    AnthropicAnswerGenerator now accepting an injectable httpx.Client —
    see generator.py's own class docstring for why this class didn't have
    this coverage before, and backend/pipeline/transcriber.py's
    SarvamSTTTranscriber (Phase 10) for the earlier precedent this
    follows. Uses httpx.MockTransport to intercept at the HTTP layer, not
    by mocking generate() itself, so the real header/JSON-building and
    response-parsing code is what's actually under test."""

    def _client_with_handler(self, handler):

        return httpx.Client(transport=httpx.MockTransport(handler))

    def _anthropic_response(self, answer_json: dict):

        return httpx.Response(200, json={"content": [{"type": "text", "text": json.dumps(answer_json)}]})

    def test_successful_generation_parses_response(self):

        evidence = [make_scored_chunk("Ambedkar drafted the Indian constitution in 1949.", 0)]
        cid = evidence[0].chunk.metadata.chunk_id

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert str(request.url) == "https://api.anthropic.com/v1/messages"
            assert request.headers["x-api-key"] == "test-key"
            assert request.headers["anthropic-version"] == "2023-06-01"
            return self._anthropic_response(
                {
                    "answer": "Ambedkar drafted the Indian constitution.",
                    "language": "en",
                    "should_answer": True,
                    "grounded": True,
                    "confidence": 0.95,
                    "sources": [cid],
                }
            )

        generator = AnthropicAnswerGenerator(api_key="test-key", client=self._client_with_handler(handler))
        result = generator.generate("Who wrote the Indian constitution?", "en", evidence)

        assert result.answer == "Ambedkar drafted the Indian constitution."
        assert result.should_answer is True
        assert result.sources == [cid]
        assert result.generator == "anthropic:claude-haiku-4-5-20251001"

    def test_sends_system_prompt_and_user_message(self):

        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content)
            return self._anthropic_response({"answer": "x", "language": "en", "should_answer": False, "grounded": False, "confidence": 0.0, "sources": []})

        evidence = [make_scored_chunk("some evidence", 0)]
        generator = AnthropicAnswerGenerator(api_key="k", client=self._client_with_handler(handler))
        generator.generate("query", "en", evidence)

        assert "system" in captured["body"]
        assert captured["body"]["messages"][0]["role"] == "user"
        assert "query" in captured["body"]["messages"][0]["content"]

    def test_http_error_status_raises_generation_request_error(self):

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"error": {"message": "rate limited"}})

        evidence = [make_scored_chunk("some evidence", 0)]
        generator = AnthropicAnswerGenerator(api_key="k", client=self._client_with_handler(handler))
        with pytest.raises(GenerationRequestError):
            generator.generate("query", "en", evidence)

    def test_network_error_raises_generation_request_error(self):

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        evidence = [make_scored_chunk("some evidence", 0)]
        generator = AnthropicAnswerGenerator(api_key="k", client=self._client_with_handler(handler))
        with pytest.raises(GenerationRequestError):
            generator.generate("query", "en", evidence)

    def test_malformed_json_response_raises_validation_error(self):

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"content": [{"type": "text", "text": "not valid json"}]})

        evidence = [make_scored_chunk("some evidence", 0)]
        generator = AnthropicAnswerGenerator(api_key="k", client=self._client_with_handler(handler))
        with pytest.raises(GenerationValidationError):
            generator.generate("query", "en", evidence)

    def test_composes_with_resilience_retry_wrapper(self):
        """Confirms AnthropicAnswerGenerator's GenerationRequestError is
        exactly the exception type Phase 8's with_retry_and_fallback()
        (and Phase 9's orchestrator.generate_answer()) already declare as
        retryable — a transient 503-then-200 sequence should resolve
        through two attempts, same pattern as
        tests/test_transcriber.py::TestSarvamWithRetryWrapper."""

        from backend.guardrails.resilience import with_retry_and_fallback

        call_count = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            call_count["n"] += 1
            if call_count["n"] < 2:
                return httpx.Response(503, json={"error": {"message": "unavailable"}})
            return self._anthropic_response({"answer": "ok", "language": "en", "should_answer": False, "grounded": False, "confidence": 0.0, "sources": []})

        evidence = [make_scored_chunk("some evidence", 0)]
        generator = AnthropicAnswerGenerator(api_key="k", client=self._client_with_handler(handler))

        result, verdict = with_retry_and_fallback(
            lambda: generator.generate("query", "en", evidence),
            retryable_exceptions=(GenerationRequestError,),
            max_attempts=3, min_wait_seconds=0.01, max_wait_seconds=0.02,
        )
        assert result.answer == "ok"
        assert verdict.passed is True
        assert verdict.details["attempts"] == 2


class TestGenerateGroundedAnswer:
    def test_empty_evidence_short_circuits_without_calling_generator(self):
        generator = ExtractiveTemplateGenerator()
        result = generate_grounded_answer(generator, "query", "en", [])
        assert result.should_answer is False
        assert result.grounded is False
        assert result.sources == []
        assert result.evidence_chunk_ids == []
        assert result.generator == "extractive_dev"

    def test_nonempty_evidence_delegates_to_generator(self):
        generator = ExtractiveTemplateGenerator(should_answer_threshold=0.05)
        evidence = [make_scored_chunk("The Indian constitution was drafted by Ambedkar.", 0, score=0.7)]
        result = generate_grounded_answer(generator, "Who wrote the constitution?", "en", evidence)
        assert result.should_answer is True
        assert "Ambedkar" in result.answer


class TestBenchmarkGenerationLatency:
    def test_returns_expected_keys(self):
        generator = ExtractiveTemplateGenerator()
        evidence = [make_scored_chunk("some text", 0, score=0.7)]
        result = benchmark_generation_latency(generator, "q", "en", evidence, repeats=3)
        assert set(result.keys()) == {
            "generator",
            "num_evidence_chunks",
            "repeats",
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "max_ms",
        }

    def test_num_evidence_chunks_reflects_input(self):
        generator = ExtractiveTemplateGenerator()
        evidence = [make_scored_chunk(f"text {i}", i, score=0.5) for i in range(3)]
        result = benchmark_generation_latency(generator, "q", "en", evidence, repeats=2)
        assert result["num_evidence_chunks"] == 3

    def test_empty_evidence_raises(self):
        generator = ExtractiveTemplateGenerator()
        with pytest.raises(ValueError):
            benchmark_generation_latency(generator, "q", "en", [], repeats=3)

    def test_latencies_are_non_negative(self):
        generator = ExtractiveTemplateGenerator()
        evidence = [make_scored_chunk("text", 0, score=0.6)]
        result = benchmark_generation_latency(generator, "q", "en", evidence, repeats=3)
        assert result["mean_ms"] >= 0
        assert result["p50_ms"] >= 0
        assert result["max_ms"] >= result["p50_ms"]
