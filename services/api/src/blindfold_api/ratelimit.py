"""In-memory sliding-window rate limiter with standard RateLimit headers."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int
    retry_after: int | None = None


def rate_limit_headers(decision: RateLimitDecision) -> dict[str, str]:
    headers = {
        "RateLimit-Limit": str(decision.limit),
        "RateLimit-Remaining": str(decision.remaining),
        "RateLimit-Reset": str(decision.reset_seconds),
    }
    if decision.retry_after is not None:
        headers["Retry-After"] = str(decision.retry_after)
    return headers


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by arbitrary bucket strings."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, bucket: str, limit: int, window_seconds: int) -> RateLimitDecision:
        now = self._clock()
        cutoff = now - window_seconds
        with self._lock:
            q = self._buckets.get(bucket)
            if q is None:
                q = deque()
                self._buckets[bucket] = q
            while q and q[0] <= cutoff:
                q.popleft()

            if len(q) >= limit:
                oldest = q[0] if q else now
                retry_after = max(1, math.ceil((oldest + window_seconds) - now))
                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_seconds=retry_after,
                    retry_after=retry_after,
                )

            q.append(now)
            oldest = q[0]
            reset_seconds = max(1, math.ceil((oldest + window_seconds) - now))
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=max(0, limit - len(q)),
                reset_seconds=reset_seconds,
                retry_after=None,
            )
