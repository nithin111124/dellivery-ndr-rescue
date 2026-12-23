"""Tests for lost write responses (server committed, response dropped/timed out)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from dellivery_tms import TMSClient, TMSUnknownOutcomeError, WriteStatus
from tests.fake_tms import FakeTMSServer

_FIXED_UTC = datetime(2026, 12, 23, 7, 0, 0, tzinfo=timezone.utc)


class LostResponseTests(unittest.TestCase):
    def test_lost_response_in_call_retry_causes_single_reschedule(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "lost_retry.db"
            server.drop_after_commit_next("POST", "/v1/shipments/AWB100/reattempt", count=1)

            with TMSClient(
                server.base_url,
                api_key="key_lost_1",
                db_path=db_path,
                max_retries=2,
                backoff_base=0.0,
                backoff_jitter=0.0,
                wall_clock_fn=lambda: _FIXED_UTC,
                sleep_fn=lambda _: None,
            ) as client:
                result = client.reattempt("AWB100", "2026-12-24", "morning", note="doorbell", attempt_no=1)

            self.assertEqual(result.status, WriteStatus.CONFIRMED)
            self.assertEqual(result.attempts_count, 2)
            # Server executed the reschedule only ONCE despite 2 HTTP POSTs
            self.assertEqual(server.reattempt_count("AWB100"), 1)
            post_reqs = [r for r in server.requests if r.method == "POST"]
            self.assertEqual(len(post_reqs), 2)
            self.assertEqual(post_reqs[0].idempotency_key, post_reqs[1].idempotency_key)

    def test_lost_response_does_not_report_success_until_resumed_and_confirmed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "lost_unknown.db"
            server.drop_after_commit_next("POST", "/v1/shipments/AWB101/reattempt", count=1)

            # First attempt with max_retries=0: response is lost after server commits -> MUST NOT report success
            with TMSClient(
                server.base_url,
                api_key="key_lost_2",
                db_path=db_path,
                max_retries=0,
                wall_clock_fn=lambda: _FIXED_UTC,
                sleep_fn=lambda _: None,
            ) as client1:
                with self.assertRaises(TMSUnknownOutcomeError) as ctx:
                    client1.reattempt("AWB101", "2026-12-24", "evening", attempt_no=1)

                err = ctx.exception
                rec = client1.get_write_record(err.idempotency_key)
                self.assertIsNotNone(rec)
                self.assertEqual(rec.status, WriteStatus.UNKNOWN)
                self.assertEqual(server.reattempt_count("AWB101"), 1)

            # Simulated restart -> resume_write confirms with same Idempotency-Key -> still 1 reschedule
            with TMSClient(
                server.base_url,
                api_key="key_lost_2",
                db_path=db_path,
                wall_clock_fn=lambda: _FIXED_UTC,
                sleep_fn=lambda _: None,
            ) as client2:
                confirmed = client2.resume_write(err.idempotency_key)
                self.assertEqual(confirmed.status, WriteStatus.CONFIRMED)
                self.assertEqual(confirmed.idempotency_key, err.idempotency_key)
                self.assertEqual(server.reattempt_count("AWB101"), 1)

    def test_read_timeout_retries_with_same_key_and_confirms_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "timeout.db"
            server.hang_next("POST", "/v1/shipments/AWB102/reattempt", delay_seconds=0.35, count=1)

            with TMSClient(
                server.base_url,
                api_key="key_timeout",
                db_path=db_path,
                timeout=0.1,
                max_retries=1,
                backoff_base=0.0,
                backoff_jitter=0.0,
                wall_clock_fn=lambda: _FIXED_UTC,
                sleep_fn=lambda _: None,
            ) as client:
                result = client.reattempt("AWB102", "2026-12-24", "afternoon", attempt_no=1)

            self.assertEqual(result.status, WriteStatus.CONFIRMED)
            self.assertEqual(result.attempts_count, 2)
            # First request timed out on client before server handled it or after; server cached key -> 1 reschedule
            self.assertEqual(server.reattempt_count("AWB102"), 1)
            post_reqs = [r for r in server.requests if r.method == "POST"]
            self.assertEqual(len(post_reqs), 2)
            self.assertEqual(post_reqs[0].idempotency_key, post_reqs[1].idempotency_key)


if __name__ == "__main__":
    unittest.main()
