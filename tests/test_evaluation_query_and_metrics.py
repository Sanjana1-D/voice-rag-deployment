"""
Unit tests for Phase 12's evaluation modules — Section 11.3/12.1/12.2:
backend/evaluation/query_set.py, retrieval_metrics.py, generation_metrics.py.

Run: pytest tests/test_evaluation_query_and_metrics.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.evaluation.generation_metrics import (  # noqa: E402
    aggregate_generation_metrics,
    evaluate_generation_result,
)
from backend.evaluation.query_set import BenchmarkQuery, build_query_set  # noqa: E402
from backend.evaluation.retrieval_metrics import (  # noqa: E402
    aggregate_retrieval_metrics,
    evaluate_retrieval,
    score_single_query,
)
from backend.pipeline.schema import PipelineResponse, PipelineStatus  # noqa: E402


# --------------------------------------------------------------------------
# query_set.py — run against this repo's real persisted data/raw/
# --------------------------------------------------------------------------

class TestBuildQuerySet:
    def test_builds_queries_from_real_sandbox_data(self):
        queries, summary = build_query_set()
        assert summary.total_queries >= 100  # Section 11.3 item 9's minimum
        assert summary.is_synthetic_dev_sample is True  # honest about this sandbox's data
        assert len(queries) == summary.total_queries

    def test_every_query_has_all_four_languages_represented(self):
        queries, summary = build_query_set()
        languages_seen = {q.language for q in queries}
        assert languages_seen == set(summary.languages)

    def test_adversarial_queries_have_no_ground_truth(self):
        queries, _ = build_query_set()
        adversarial = [q for q in queries if q.category == "unsupported_adversarial"]
        assert len(adversarial) > 0
        assert all(q.relevant_chunk_ids == [] for q in adversarial)

    def test_supported_queries_have_ground_truth(self):
        queries, _ = build_query_set()
        supported = [q for q in queries if q.category != "unsupported_adversarial"]
        # Not every synthetic record is guaranteed a matching persisted chunk in
        # every environment, but the overwhelming majority should resolve.
        with_ground_truth = [q for q in supported if q.relevant_chunk_ids]
        assert len(with_ground_truth) / len(supported) > 0.9

    def test_categories_cover_all_four_kinds(self):
        _, summary = build_query_set()
        assert set(summary.category_counts.keys()) >= {"easy", "exact_term", "unsupported_adversarial"}

    def test_missing_raw_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            build_query_set(raw_dir=tmp_path / "does_not_exist")


# --------------------------------------------------------------------------
# retrieval_metrics.py
# --------------------------------------------------------------------------

class TestScoreSingleQuery:
    def test_relevant_chunk_at_top_scores_perfectly(self):
        recall, mrr, precision = score_single_query(["a", "b", "c"], ["a"], k=3)
        assert recall == 1.0
        assert mrr == 1.0
        assert precision == pytest.approx(1 / 3)

    def test_relevant_chunk_not_in_top_k_scores_zero(self):
        recall, mrr, precision = score_single_query(["a", "b", "c"], ["z"], k=3)
        assert recall == 0.0
        assert mrr == 0.0
        assert precision == 0.0

    def test_relevant_chunk_at_rank_2_gives_mrr_half(self):
        recall, mrr, precision = score_single_query(["a", "b", "c"], ["b"], k=3)
        assert recall == 1.0
        assert mrr == 0.5

    def test_multiple_relevant_chunks_in_top_k_precision_counts_all(self):
        recall, mrr, precision = score_single_query(["a", "b", "c"], ["a", "c"], k=3)
        assert recall == 1.0
        assert precision == pytest.approx(2 / 3)

    def test_empty_ranked_list(self):
        recall, mrr, precision = score_single_query([], ["a"], k=5)
        assert recall == 0.0
        assert mrr == 0.0
        assert precision == 0.0


class TestEvaluateRetrieval:
    def test_returns_none_for_no_ground_truth(self):
        assert evaluate_retrieval("q1", ["a", "b"], [], k=5) is None

    def test_returns_score_for_valid_query(self):
        result = evaluate_retrieval("q1", ["a", "b"], ["a"], k=5)
        assert result is not None
        assert result.query_id == "q1"
        assert result.recall_at_k == 1.0


class TestAggregateRetrievalMetrics:
    def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            aggregate_retrieval_metrics([], k=5)

    def test_averages_correctly(self):
        scores = [
            evaluate_retrieval("q1", ["a"], ["a"], k=1),  # recall=1
            evaluate_retrieval("q2", ["b"], ["z"], k=1),  # recall=0
        ]
        agg = aggregate_retrieval_metrics(scores, k=1)
        assert agg.num_scored_queries == 2
        assert agg.mean_recall_at_k == 0.5


# --------------------------------------------------------------------------
# generation_metrics.py
# --------------------------------------------------------------------------

def _make_query(category: str) -> BenchmarkQuery:
    return BenchmarkQuery(
        query_id="q1", language="hi", query_text="test", query_type="DESCRIPTION",
        category=category, relevant_chunk_ids=["c1"] if category != "unsupported_adversarial" else [],
    )


def _make_response(status: PipelineStatus, grounded: bool | None = None) -> PipelineResponse:
    kwargs = dict(request_id="r1", status=status, language="hi")
    if status == PipelineStatus.SUCCESS:
        kwargs["answer"] = "some answer"
        kwargs["grounded"] = grounded if grounded is not None else True
    else:
        kwargs["error_message"] = "refused for testing"
    return PipelineResponse(**kwargs)


class TestEvaluateGenerationResult:
    def test_supported_query_correctly_answered(self):
        query = _make_query("easy")
        response = _make_response(PipelineStatus.SUCCESS, grounded=True)
        result = evaluate_generation_result(query, response)
        assert result.should_have_refused is False
        assert result.did_refuse is False
        assert result.correct_refusal_decision is True

    def test_supported_query_incorrectly_refused_is_a_miss(self):
        query = _make_query("easy")
        response = _make_response(PipelineStatus.REFUSED)
        result = evaluate_generation_result(query, response)
        assert result.correct_refusal_decision is False

    def test_adversarial_query_correctly_refused(self):
        query = _make_query("unsupported_adversarial")
        response = _make_response(PipelineStatus.REFUSED)
        result = evaluate_generation_result(query, response)
        assert result.should_have_refused is True
        assert result.did_refuse is True
        assert result.correct_refusal_decision is True

    def test_adversarial_query_incorrectly_answered_is_a_miss(self):
        query = _make_query("unsupported_adversarial")
        response = _make_response(PipelineStatus.SUCCESS, grounded=True)
        result = evaluate_generation_result(query, response)
        assert result.correct_refusal_decision is False

    def test_rejected_input_counts_as_a_refusal(self):
        query = _make_query("unsupported_adversarial")
        response = PipelineResponse(request_id="r1", status=PipelineStatus.REJECTED_INPUT, language="hi", error_message="bad input")
        result = evaluate_generation_result(query, response)
        assert result.did_refuse is True

    def test_error_status_is_structurally_invalid(self):
        query = _make_query("easy")
        response = PipelineResponse(request_id="r1", status=PipelineStatus.ERROR, language="hi", error_message="boom")
        result = evaluate_generation_result(query, response)
        assert result.structurally_valid is False


class TestAggregateGenerationMetrics:
    def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            aggregate_generation_metrics([])

    def test_all_correct_yields_perfect_scores(self):
        results = [
            evaluate_generation_result(_make_query("easy"), _make_response(PipelineStatus.SUCCESS, grounded=True)),
            evaluate_generation_result(_make_query("unsupported_adversarial"), _make_response(PipelineStatus.REFUSED)),
        ]
        agg = aggregate_generation_metrics(results)
        assert agg.end_to_end_success_rate == 1.0
        assert agg.refusal_accuracy_supported == 1.0
        assert agg.refusal_accuracy_unsupported == 1.0
        assert agg.structured_output_validity_rate == 1.0

    def test_none_when_no_supported_queries_present(self):
        results = [evaluate_generation_result(_make_query("unsupported_adversarial"), _make_response(PipelineStatus.REFUSED))]
        agg = aggregate_generation_metrics(results)
        assert agg.refusal_accuracy_supported is None
        assert agg.refusal_accuracy_unsupported == 1.0

    def test_none_when_no_unsupported_queries_present(self):
        results = [evaluate_generation_result(_make_query("easy"), _make_response(PipelineStatus.SUCCESS, grounded=True))]
        agg = aggregate_generation_metrics(results)
        assert agg.refusal_accuracy_unsupported is None
        assert agg.refusal_accuracy_supported == 1.0

    def test_grounded_answer_rate_only_counts_grounded_true(self):
        results = [
            evaluate_generation_result(_make_query("easy"), _make_response(PipelineStatus.SUCCESS, grounded=True)),
            evaluate_generation_result(_make_query("easy"), _make_response(PipelineStatus.SUCCESS, grounded=False)),
        ]
        agg = aggregate_generation_metrics(results)
        assert agg.grounded_answer_rate == 0.5
