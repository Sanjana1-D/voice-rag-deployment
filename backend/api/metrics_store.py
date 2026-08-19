"""
In-memory metrics recording for GET /api/metrics (Section 14).

Deliberately in-memory and process-local, not a real time-series store --
this is the honest scope for Phase 11: it records what THIS running
server process has actually handled since it started, nothing fabricated,
nothing borrowed from another run. A production deployment would persist
this to something durable across restarts/replicas (Prometheus, a
database) -- flagged as a real, reasonable Phase 14 (Deployment) upgrade,
not implemented speculatively here without a concrete deployment target
to design it against.

Thread safety matters: FastAPI runs sync `def` route handlers (which is
what every route in main.py is, since VoiceRAGOrchestrator's own methods
are synchronous -- Phase 9's own design) in a thread pool, so concurrent
requests can call `record()` concurrently. A plain list/dict without a
lock would risk a lost update under concurrent access; the lock here is
cheap (record() is called once per request, well off the hot path that
Section 11's sub-200ms target actually cares about).

"Non-sensitive" per Section 14: record() only reads status/language/
stage_timings off a PipelineResponse -- never `answer`, `transcript`, or
`sources`, which could contain user query content.
"""
from __future__ import annotations

import threading
from collections import Counter, deque

from backend.evaluation.metrics import compute_latency_percentiles
from backend.pipeline.schema import PipelineResponse


class InMemoryMetricsStore:
    def __init__(self, max_samples: int = 5000) -> None:
        self._lock = threading.Lock()
        self._status_counts: Counter = Counter()
        self._language_counts: Counter = Counter()
        self._total_rag_ms: deque = deque(maxlen=max_samples)
        self._total_voice_to_answer_ms: deque = deque(maxlen=max_samples)
        self._total_requests = 0

    def record(self, response: PipelineResponse) -> None:
        with self._lock:
            self._total_requests += 1
            self._status_counts[response.status.value] += 1
            self._language_counts[response.language] += 1
            if response.stage_timings.total_rag_ms is not None:
                self._total_rag_ms.append(response.stage_timings.total_rag_ms)
            if response.stage_timings.total_voice_to_answer_ms is not None:
                self._total_voice_to_answer_ms.append(response.stage_timings.total_voice_to_answer_ms)

    def summary(self) -> dict:
        with self._lock:
            rag_samples = list(self._total_rag_ms)
            voice_samples = list(self._total_voice_to_answer_ms)
            return {
                "total_requests": self._total_requests,
                "status_counts": dict(self._status_counts),
                "language_counts": dict(self._language_counts),
                "total_rag_latency_ms": compute_latency_percentiles(rag_samples).to_dict() if rag_samples else None,
                "total_voice_to_answer_latency_ms": (
                    compute_latency_percentiles(voice_samples).to_dict() if voice_samples else None
                ),
            }


# Process-wide singleton -- one running server process has exactly one
# metrics store, matching this module's own "this process's own traffic"
# scope. Deliberately module-level rather than routed through
# dependencies.py's lru_cache pattern: it needs to be mutated (record())
# from route handlers as a side effect, not just constructed once and read.
metrics_store = InMemoryMetricsStore()
