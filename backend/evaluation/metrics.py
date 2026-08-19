"""
Latency percentile computation — Section 11.2:

  "P50 — median latency. P70 — 70th percentile. P100 — maximum observed
  latency in the benchmark set. Also report minimum, mean, and sample
  count for transparency."

This is deliberately a small, standalone utility in backend/evaluation/
(not inlined into backend/api/) because it is shared by two different
consumers with different sample sizes and different honesty obligations:

  - backend/api/metrics_store.py (Phase 11): aggregates whatever live
    traffic this running server process has actually handled. Sample size
    could be anywhere from 0 to thousands, and grows continuously.
  - Phase 12's evaluation harness (not yet built): the real Section 11.3
    "representative query set, 100+/200+ queries" benchmark run.

Both need the exact same P50/P70/P100/min/mean/count computation — Section
11's own "NOTE: Never invent latency numbers" applies equally to both, so
there is exactly one implementation, not two that could quietly drift
apart (e.g. one rounding differently, or using a different percentile
interpolation method, producing two different "P70" numbers for the same
data depending which code path computed it).
"""
from __future__ import annotations

import statistics


class LatencyPercentiles:
    """Returned by compute_latency_percentiles(). A dataclass-like
    pydantic-free container (this module is deliberately dependency-light
    — statistics is stdlib — so it can be imported from either the API
    layer or a future standalone CLI benchmark script without pulling in
    FastAPI/pydantic just to compute a percentile)."""

    __slots__ = ("p50", "p70", "p100", "min", "mean", "count")

    def __init__(self, p50: float, p70: float, p100: float, min_: float, mean: float, count: int) -> None:
        self.p50 = p50
        self.p70 = p70
        self.p100 = p100
        self.min = min_
        self.mean = mean
        self.count = count

    def to_dict(self) -> dict:
        return {
            "p50_ms": self.p50,
            "p70_ms": self.p70,
            "p100_ms": self.p100,
            "min_ms": self.min,
            "mean_ms": self.mean,
            "count": self.count,
        }


def _percentile(sorted_values: list[float], p: float) -> float:
    """Nearest-rank percentile (matches the same interpolation-free
    approach already used by benchmark_reranker_latency (Phase 6) and
    benchmark_generation_latency (Phase 7) — kept consistent rather than
    switching to a different interpolation method here, so a "P70" means
    the same computation everywhere in this codebase.)"""
    if not sorted_values:
        raise ValueError("Cannot compute a percentile of an empty list.")
    idx = min(len(sorted_values) - 1, int(round(p * (len(sorted_values) - 1))))
    return round(sorted_values[idx], 3)


def compute_latency_percentiles(latencies_ms: list[float]) -> LatencyPercentiles:
    if not latencies_ms:
        raise ValueError("Cannot compute latency percentiles from an empty sample — Section 11's "
                          "\"never invent latency numbers\" applies to an empty set too: there is no "
                          "honest P50 of zero measurements.")

    sorted_latencies = sorted(latencies_ms)
    return LatencyPercentiles(
        p50=_percentile(sorted_latencies, 0.50),
        p70=_percentile(sorted_latencies, 0.70),
        p100=_percentile(sorted_latencies, 1.00),
        min_=round(min(latencies_ms), 3),
        mean=round(statistics.mean(latencies_ms), 3),
        count=len(latencies_ms),
    )
