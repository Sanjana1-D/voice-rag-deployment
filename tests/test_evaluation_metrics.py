"""
Unit tests for backend/evaluation/metrics.py (Phase 11 groundwork,
Section 11.2).

Run: pytest tests/test_evaluation_metrics.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.evaluation.metrics import compute_latency_percentiles  # noqa: E402


class TestComputeLatencyPercentiles:
    def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            compute_latency_percentiles([])

    def test_single_value_all_percentiles_equal_it(self):
        result = compute_latency_percentiles([42.0])
        assert result.p50 == result.p70 == result.p100 == result.min == result.mean == 42.0
        assert result.count == 1

    def test_p100_is_the_maximum(self):
        result = compute_latency_percentiles([10, 20, 30, 40, 100])
        assert result.p100 == 100

    def test_min_is_the_minimum(self):
        result = compute_latency_percentiles([50, 10, 30])
        assert result.min == 10

    def test_count_matches_sample_size(self):
        result = compute_latency_percentiles([1, 2, 3, 4, 5, 6, 7])
        assert result.count == 7

    def test_mean_is_arithmetic_mean(self):
        result = compute_latency_percentiles([10, 20, 30])
        assert result.mean == 20.0

    def test_p50_is_median_for_odd_sample(self):
        result = compute_latency_percentiles([1, 2, 3, 4, 5])
        assert result.p50 == 3

    def test_unsorted_input_handled_correctly(self):
        result = compute_latency_percentiles([5, 1, 4, 2, 3])
        assert result.min == 1
        assert result.p100 == 5

    def test_to_dict_has_expected_keys(self):
        result = compute_latency_percentiles([1, 2, 3])
        d = result.to_dict()
        assert set(d.keys()) == {"p50_ms", "p70_ms", "p100_ms", "min_ms", "mean_ms", "count"}

    def test_p70_greater_or_equal_p50_for_monotonic_sample(self):
        result = compute_latency_percentiles(list(range(1, 101)))  # 1..100
        assert result.p70 >= result.p50
        assert result.p100 >= result.p70
