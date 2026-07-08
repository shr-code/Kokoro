from __future__ import annotations

import time
from collections import defaultdict, deque


class RateLimitError(Exception):
    """Raised when a caller exceeds their per-minute request budget."""


class RateLimiter:
    """In-process sliding-window rate limiter keyed by caller identity.

    Adequate for the current single-instance scale; a distributed deployment would need a
    shared store. A non-positive limit disables enforcement.
    """

    def __init__(self, limit_per_minute: int) -> None:
        self._limit = limit_per_minute
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        if self._limit <= 0:
            return
        now = time.monotonic()
        window = self._events[key]
        cutoff = now - 60.0
        while window and window[0] < cutoff:
            window.popleft()
        if len(window) >= self._limit:
            raise RateLimitError(f"rate limit exceeded: {self._limit} requests/minute")
        window.append(now)
