"""
Basic per-IP rate limiting for public endpoints (Section 17: "Add basic
rate limiting on public endpoints"). `RATE_LIMIT_PER_MINUTE` has been
sitting in `.env.example` since Phase 0 but was never actually wired up
anywhere in the backend until Phase 14 -- confirmed absent by grepping
the whole backend/ tree for it outside this file's own env read, then
fixed here rather than left as a checklist item marked done that wasn't.

Deliberately in-memory and process-local, the same honest scope
`metrics_store.py` already documents for itself: this limits requests
against THIS running server process's own memory, not a shared store
across replicas. A multi-replica production deployment would need a
shared backend (Redis, etc.) for this to be a real limit rather than a
per-replica one -- flagged here rather than silently pretended away,
matching this project's own established disclosure standard. For a
single Railway service instance (this project's actual deployment
target per docs/DEPLOYMENT.md), that gap doesn't apply.

Sliding-window-by-bucket, not a precise sliding log: tracks request
timestamps per client key in a deque, evicts anything older than 60s on
each check. Good enough for "basic" (the spec's own word) without
pulling in a dependency (e.g. slowapi) for a single-process limiter this
small.
"""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

WINDOW_SECONDS = 60.0


class InMemoryRateLimiter:
    def __init__(self, requests_per_minute: int) -> None:
        self.requests_per_minute = requests_per_minute
        self._lock = threading.Lock()
        self._hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str) -> None:
        """Raises HTTPException(429) if `key` has exceeded the limit in
        the trailing 60s window; otherwise records this hit and returns."""
        if self.requests_per_minute <= 0:
            # 0 or negative is an explicit "disabled" escape hatch for local
            # dev / tests, not a silent bypass -- RATE_LIMIT_PER_MINUTE's
            # own .env.example default (60) does not hit this path.
            return
        now = time.monotonic()
        with self._lock:
            bucket = self._hits[key]
            cutoff = now - WINDOW_SECONDS
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.requests_per_minute:
                retry_after = max(1, int(WINDOW_SECONDS - (now - bucket[0])))
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Try again shortly.",
                    headers={"Retry-After": str(retry_after)},
                )
            bucket.append(now)

    def reset(self) -> None:
        """Test-only: clears all tracked hits. The process-wide `rate_limiter`
        singleton below persists for the life of the test process, not just
        one test module -- without this, a test that intentionally trips the
        429 path would leave the shared singleton's bucket populated for
        whatever test runs after it in the same session, an order-dependent
        flake waiting to happen. Not used by main.py in normal operation."""
        with self._lock:
            self._hits.clear()


def _client_key(request: Request) -> str:
    """Best-effort client identity for rate limiting. `request.client.host`
    is what uvicorn sees directly -- correct for Railway's own edge
    (single hop to the container) but would need `X-Forwarded-For`
    handling if another reverse proxy were added in front; not needed for
    this project's actual deployment target, so not built speculatively."""
    if request.client:
        return request.client.host
    return "unknown"


# Process-wide singleton, same lifecycle reasoning as metrics_store: reads
# RATE_LIMIT_PER_MINUTE once at import time. Tests that need a different
# limit construct their own InMemoryRateLimiter directly rather than
# mutating this singleton's env-derived value after the fact.
rate_limiter = InMemoryRateLimiter(int(os.environ.get("RATE_LIMIT_PER_MINUTE", 60)))


def enforce_rate_limit(request: Request) -> None:
    """FastAPI dependency -- add via `Depends(enforce_rate_limit)` on any
    route that should be rate limited."""
    rate_limiter.check(_client_key(request))
