"""
Unit tests for backend/evaluation/calibration.py — Section 10.1's
calibrate-empirically NOTE, Phase 13.

Run: pytest tests/test_evaluation_calibration.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.chunking.schema import Chunk, ChunkMetadata, ChunkStrategy, make_chunk_id, make_passage_id  # noqa: E402
from backend.evaluation.calibration import (  # noqa: E402
    ThresholdCandidateResult,
    best_threshold_by_accuracy,
    best_threshold_by_balanced_rate,
    sweep_retrieval_confidence_threshold,
)
from backend.evaluation.query_set import BenchmarkQuery  # noqa: E402
from backend.generation.generator import get_answer_generator  # noqa: E402
from backend.guardrails.grounding import get_grounding_verifier  # noqa: E402
from backend.guardrails.prompt_injection import PromptInjectionDetector  # noqa: E402
from backend.guardrails.safety import get_safety_classifier  # noqa: E402
from backend.pipeline.orchestrator import VoiceRAGOrchestrator  # noqa: E402
from backend.pipeline.transcriber import MockTranscriber  # noqa: E402
from backend.retrieval.bm25_index import BM25Index  # noqa: E402
from backend.retrieval.embeddings import get_embedding_provider  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.retrieval.reranker import get_reranker  # noqa: E402
from backend.retrieval.vector_store import QdrantVectorStore  # noqa: E402

LANGUAGE = "hi"


def _make_chunk(text: str, position: int) -> Chunk:
    passage_id = make_passage_id(LANGUAGE, position, 0)
    metadata = ChunkMetadata(
        chunk_id=make_chunk_id(passage_id, ChunkStrategy.METADATA_AWARE, 0), passage_id=passage_id,
        language=LANGUAGE, target_lang="hin_Deva", chunk_strategy=ChunkStrategy.METADATA_AWARE,
        chunk_position=0, query_id=position, query_type="PERSON", is_selected_passage=True,
        source_field="Translated_passages", char_start=0, char_end=len(text),
    )
    return Chunk(metadata=metadata, text=text)


@pytest.fixture()
def orchestrator() -> VoiceRAGOrchestrator:
    chunks = [_make_chunk("Ambedkar drafted the Indian constitution.", 0)]
    embed_provider = get_embedding_provider("hashing_dev")
    vecs = np.array(embed_provider.embed([f"passage: {c.text}" for c in chunks]))

    vs = QdrantVectorStore(collection_name="test_calibration", vector_size=vecs.shape[1], path=":memory:")
    vs.create_collection(recreate=True)
    vs.upsert_chunks(chunks, vecs)

    bm25 = BM25Index.build(chunks)
    retriever = HybridRetriever(vector_store=vs, embedding_provider=embed_provider, bm25_indexes={LANGUAGE: bm25})

    return VoiceRAGOrchestrator(
        hybrid_retriever=retriever, reranker=get_reranker("lexical_overlap_dev"),
        answer_generator=get_answer_generator("extractive_dev"),
        injection_detector=PromptInjectionDetector(), safety_classifier=get_safety_classifier(),
        grounding_verifier=get_grounding_verifier(), transcriber=MockTranscriber(),
    )


@pytest.fixture()
def mixed_queries() -> list[BenchmarkQuery]:
    ambedkar_id = _make_chunk("Ambedkar drafted the Indian constitution.", 0).metadata.chunk_id
    return [
        BenchmarkQuery(
            query_id="hi:0", language=LANGUAGE, query_text="Who drafted the Indian constitution?",
            query_type="PERSON", category="easy", relevant_chunk_ids=[ambedkar_id],
        ),
        BenchmarkQuery(
            query_id="hi:adv", language=LANGUAGE, query_text="What is the airspeed of a swallow?",
            query_type="ADVERSARIAL", category="unsupported_adversarial", relevant_chunk_ids=[],
        ),
    ]


class TestSweepRetrievalConfidenceThreshold:
    def test_returns_one_result_per_candidate(self, orchestrator, mixed_queries):
        results = sweep_retrieval_confidence_threshold(orchestrator, mixed_queries, candidates=[0.0, 0.5, 1.0])
        assert len(results) == 3
        assert [r.threshold for r in results] == [0.0, 0.5, 1.0]

    def test_threshold_zero_allows_everything(self, orchestrator, mixed_queries):
        results = sweep_retrieval_confidence_threshold(orchestrator, mixed_queries, candidates=[0.0])
        r = results[0]
        assert r.incorrectly_blocked_supported == 0
        assert r.incorrectly_allowed_unsupported == 1  # the adversarial query passes through at threshold 0

    def test_threshold_above_max_score_blocks_everything(self, orchestrator, mixed_queries):
        results = sweep_retrieval_confidence_threshold(orchestrator, mixed_queries, candidates=[999.0])
        r = results[0]
        assert r.correctly_allowed_supported == 0
        assert r.correctly_blocked_unsupported == 1

    def test_default_candidates_span_0_to_0_2(self, orchestrator, mixed_queries):
        results = sweep_retrieval_confidence_threshold(orchestrator, mixed_queries)
        thresholds = [r.threshold for r in results]
        assert thresholds[0] == 0.0
        assert thresholds[-1] == 0.2
        assert len(thresholds) == 21

    def test_skips_languages_with_no_bm25_index(self, orchestrator, mixed_queries):
        no_index = [q.model_copy(update={"language": "zz"}) for q in mixed_queries]
        results = sweep_retrieval_confidence_threshold(orchestrator, no_index, candidates=[0.0])
        # No scoped queries -> every candidate reports zero counts, not an error.
        assert results[0].correctly_allowed_supported == 0
        assert results[0].correctly_blocked_unsupported == 0

    def test_rates_computed_correctly(self, orchestrator, mixed_queries):
        results = sweep_retrieval_confidence_threshold(orchestrator, mixed_queries, candidates=[0.0])
        r = results[0]
        assert r.allow_rate_supported == 1.0  # 1/1 supported query allowed
        assert r.block_rate_unsupported == 0.0  # 0/1 adversarial query blocked


class TestBestThresholdSelectors:
    def _make_result(self, threshold, allow_rate, block_rate, accuracy):
        return ThresholdCandidateResult(
            threshold=threshold, correctly_allowed_supported=0, incorrectly_blocked_supported=0,
            correctly_blocked_unsupported=0, incorrectly_allowed_unsupported=0,
            accuracy=accuracy, allow_rate_supported=allow_rate, block_rate_unsupported=block_rate,
        )

    def test_best_by_accuracy_empty_raises(self):
        with pytest.raises(ValueError):
            best_threshold_by_accuracy([])

    def test_best_by_balanced_rate_empty_raises(self):
        with pytest.raises(ValueError):
            best_threshold_by_balanced_rate([])

    def test_accuracy_picker_can_pick_block_nothing_threshold(self):
        # Demonstrates the real, documented failure mode: raw accuracy
        # favors "block nothing" on an imbalanced set.
        results = [
            self._make_result(0.0, allow_rate=1.0, block_rate=0.0, accuracy=0.95),
            self._make_result(0.5, allow_rate=0.9, block_rate=1.0, accuracy=0.90),
        ]
        assert best_threshold_by_accuracy(results).threshold == 0.0

    def test_balanced_rate_picker_prefers_the_balanced_candidate(self):
        results = [
            self._make_result(0.0, allow_rate=1.0, block_rate=0.0, accuracy=0.95),
            self._make_result(0.5, allow_rate=0.9, block_rate=1.0, accuracy=0.90),
        ]
        # min(1.0, 0.0)=0.0 vs min(0.9, 1.0)=0.9 -> second candidate wins.
        assert best_threshold_by_balanced_rate(results).threshold == 0.5

    def test_balanced_rate_picker_breaks_ties_toward_lower_threshold(self):
        results = [
            self._make_result(0.1, allow_rate=0.8, block_rate=0.8, accuracy=0.8),
            self._make_result(0.2, allow_rate=0.8, block_rate=0.8, accuracy=0.8),
        ]
        assert best_threshold_by_balanced_rate(results).threshold == 0.1
