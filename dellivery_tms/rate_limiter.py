"""Thread-safe per-key sliding-window rate limiter and Retry-After parser."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import threading
import time
from typing import Callable


def parse_retry_after(
    header_value: str | None,
    *,
    now_utc: datetime | None = None,
) -> float | None:
    """Parse an HTTP Retry-After header (numeric seconds or RFC HTTP-date).

    Returns delay in seconds (>= 0.0), or None if absent/unparseable.
    """
    if header_value is None:
        return None
    cleaned = header_value.strip()
    if not cleaned:
        return None

    try:
        seconds = float(cleaned)
    except ValueError:
        seconds = math.nan

    if not math.isnan(seconds):
        if math.isinf(seconds):
            return None
        return max(0.0, seconds)

    try:
        target_dt = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, IndexError):
        return None

    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=timezone.utc)
    reference = now_utc or datetime.now(timezone.utc)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    return max(0.0, (target_dt - reference).total_seconds())


@dataclass
class _KeyBucket:
    timestamps: deque[float] = field(default_factory=deque)
    blocked_until: float = 0.0


class RateLimiter:
    """Per-key-hash sliding-window rate limiter with Retry-After cooldown support."""

    def __init__(
        self,
        *,
        max_rpm: int = 30,
        window_seconds: float = 60.0,
        clock_fn: Callable[[], float] | None = None,
        wall_clock_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if max_rpm < 1:
            raise ValueError("max_rpm must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")

        self._max_rpm = int(max_rpm)
        self._window_seconds = float(window_seconds)
        self._clock_fn = clock_fn or time.monotonic
        self._wall_clock_fn = wall_clock_fn or (lambda: datetime.now(timezone.utc))
        self._sleep_fn = sleep_fn or time.sleep
        self._lock = threading.Lock()
        self._buckets: dict[str, _KeyBucket] = {}

    @property
    def max_rpm(self) -> int:
        return self._max_rpm

    @property
    def window_seconds(self) -> float:
        return self._window_seconds

    def wall_now(self) -> datetime:
        return self._wall_clock_fn()

    def acquire(self, key_hash: str) -> float:
        """Wait if necessary and reserve one request slot for ``key_hash``.

        Returns the total seconds waited.
        """
        total_slept = 0.0
        while True:
            wait_seconds = 0.0
            with self._lock:
                now = self._clock_fn()
                bucket = self._buckets.setdefault(key_hash, _KeyBucket())
                cutoff = now - self._window_seconds
                while bucket.timestamps and bucket.timestamps[0] <= cutoff:
                    bucket.timestamps.popleft()

                cooldown_wait = max(0.0, bucket.blocked_until - now)
                window_wait = 0.0
                if len(bucket.timestamps) >= self._max_rpm:
                    oldest = bucket.timestamps[0]
                    window_wait = max(0.0, (oldest + self._window_seconds) - now)
                    if window_wait == 0.0:
                        bucket.timestamps.popleft()

                wait_seconds = max(cooldown_wait, window_wait)
                if wait_seconds <= 0.0 and len(bucket.timestamps) < self._max_rpm:
                    bucket.timestamps.append(now)
                    return total_slept

            if wait_seconds <= 0.0:
                wait_seconds = 0.001
            self._sleep_fn(wait_seconds)
            total_slept += wait_seconds

    def record_retry_after(self, key_hash: str, delay_seconds: float) -> float:
        """Enforce a server-requested cooldown across subsequent requests for ``key_hash``."""
        clamped = max(0.0, float(delay_seconds))
        with self._lock:
            now = self._clock_fn()
            bucket = self._buckets.setdefault(key_hash, _KeyBucket())
            target = now + clamped
            if target > bucket.blocked_until:
                bucket.blocked_until = target
            return clamped

    def active_count(self, key_hash: str) -> int:
        """Return number of requests currently inside the sliding window for ``key_hash``."""
        with self._lock:
            bucket = self._buckets.get(key_hash)
            if bucket is None:
                return 0
            now = self._clock_fn()
            cutoff = now - self._window_seconds
            while bucket.timestamps and bucket.timestamps[0] <= cutoff:
                bucket.timestamps.popleft()
            return len(bucket.timestamps)

    def has_background_budget(self, key_hash: str, *, reserve_for_live: int = 10) -> bool:
        """Return True when enough rate-limit headroom remains for background work."""
        with self._lock:
            bucket = self._buckets.get(key_hash)
            if bucket is None:
                return True
            now = self._clock_fn()
            if bucket.blocked_until > now:
                return False
            cutoff = now - self._window_seconds
            while bucket.timestamps and bucket.timestamps[0] <= cutoff:
                bucket.timestamps.popleft()
            allowed_for_bg = max(1, self._max_rpm - max(0, int(reserve_for_live)))
            return len(bucket.timestamps) < allowed_for_bg
