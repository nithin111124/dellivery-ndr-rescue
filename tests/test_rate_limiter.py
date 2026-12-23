"""Tests for per-key 30 RPM sliding-window rate limiting and 429 Retry-After."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
import tempfile
import unittest

from dellivery_tms import TMSClient, TMSRateLimitError, hash_api_key
from tests.fake_tms import FakeTMSServer


class _FakeClock:
    def __init__(self, start_mono: float = 100.0, start_utc: datetime | None = None) -> None:
        self.mono = start_mono
        self.utc = start_utc or datetime(2026, 12, 23, 7, 0, 0, tzinfo=timezone.utc)
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.mono

    def wall_utc(self) -> datetime:
        return self.utc

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.mono += seconds
        self.utc += timedelta(seconds=seconds)


class RateLimiterTests(unittest.TestCase):
    def test_30_rpm_limit_blocks_31st_request_and_isolates_keys(self) -> None:
        clock = _FakeClock()
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "tms.db"
            with TMSClient(
                server.base_url,
                db_path=db_path,
                max_rpm=30,
                window_seconds=60.0,
                clock_fn=clock.monotonic,
                wall_clock_fn=clock.wall_utc,
                sleep_fn=clock.sleep,
            ) as client:
                key_a = "test_key_alpha"
                key_b = "test_key_beta"

                # 30 requests for key_a fit inside the 60s window with zero sleeps.
                for _ in range(30):
                    client.get_shipment("DLV100", api_key=key_a)
                self.assertEqual(clock.sleeps, [])

                # Key B has its own isolated 30 RPM bucket and does not sleep.
                client.get_shipment("DLV100", api_key=key_b)
                self.assertEqual(clock.sleeps, [])

                # Request #31 for Key A must wait until the 60.0s window expires.
                client.get_shipment("DLV100", api_key=key_a)
                self.assertEqual(len(clock.sleeps), 1)
                self.assertAlmostEqual(clock.sleeps[0], 60.0, places=6)

                # Confirm limiter buckets store hashes, never raw keys.
                self.assertIn(hash_api_key(key_a), client._limiter._buckets)
                self.assertNotIn(key_a, client._limiter._buckets)

    def test_obeys_numeric_retry_after_on_429_across_subsequent_calls(self) -> None:
        clock = _FakeClock()
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "tms.db"
            server.rate_limit_next("GET", "/v1/shipments/DLV200", retry_after="4.5", count=1)

            with TMSClient(
                server.base_url,
                api_key="key_429_num",
                db_path=db_path,
                clock_fn=clock.monotonic,
                wall_clock_fn=clock.wall_utc,
                sleep_fn=clock.sleep,
            ) as client:
                shipment = client.get_shipment("DLV200")
                self.assertEqual(shipment["awb"], "DLV200")
                self.assertEqual(len(clock.sleeps), 1)
                self.assertGreaterEqual(clock.sleeps[0], 4.5)

                # Another subsequent request with the same key when cooldown is still active
                client._limiter.record_retry_after(hash_api_key("key_429_num"), 3.0)
                clock.sleeps.clear()
                client.get_shipment("DLV200B")
                self.assertEqual(len(clock.sleeps), 1)
                self.assertGreaterEqual(clock.sleeps[0], 3.0)

    def test_thread_safe_window_enforcement_across_concurrent_threads(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from dellivery_tms import RateLimiter

        now_holder = [0.0]
        sleeps: list[float] = []
        import threading

        clk_lock = threading.Lock()

        def mono() -> float:
            with clk_lock:
                return now_holder[0]

        def sleep(dt: float) -> None:
            with clk_lock:
                sleeps.append(dt)
                now_holder[0] += dt

        limiter = RateLimiter(max_rpm=5, window_seconds=10.0, clock_fn=mono, sleep_fn=sleep)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(limiter.acquire, "sha256:concurrent") for _ in range(10)]
            for f in futures:
                f.result()

        # First 5 fit at t=0, remaining 5 must trigger at least one 10s window wait
        self.assertTrue(len(sleeps) >= 1)
        self.assertGreaterEqual(sum(sleeps), 10.0)

    def test_obeys_http_date_retry_after_on_429(self) -> None:
        start_utc = datetime(2026, 12, 23, 7, 0, 0, tzinfo=timezone.utc)
        clock = _FakeClock(start_utc=start_utc)
        retry_dt = start_utc + timedelta(seconds=7)
        retry_header = format_datetime(retry_dt, usegmt=True)

        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "tms.db"
            server.rate_limit_next("GET", "/v1/shipments/DLV201", retry_after=retry_header, count=1)

            with TMSClient(
                server.base_url,
                api_key="key_429_date",
                db_path=db_path,
                clock_fn=clock.monotonic,
                wall_clock_fn=clock.wall_utc,
                sleep_fn=clock.sleep,
            ) as client:
                shipment = client.get_shipment("DLV201")
                self.assertEqual(shipment["awb"], "DLV201")
                self.assertEqual(len(clock.sleeps), 1)
                self.assertAlmostEqual(clock.sleeps[0], 7.0, places=3)

    def test_exhausted_429_raises_rate_limit_error(self) -> None:
        clock = _FakeClock()
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "tms.db"
            server.rate_limit_next("GET", "/v1/shipments/DLV202", retry_after="1", count=3)

            with TMSClient(
                server.base_url,
                api_key="key_429_fail",
                db_path=db_path,
                max_rate_limit_retries=1,
                clock_fn=clock.monotonic,
                wall_clock_fn=clock.wall_utc,
                sleep_fn=clock.sleep,
            ) as client:
                with self.assertRaises(TMSRateLimitError):
                    client.get_shipment("DLV202")


if __name__ == "__main__":
    unittest.main()
