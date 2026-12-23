"""Tests for SQLite pre-send Idempotency-Key persistence, reuse, restart, and UNKNOWN resume."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest

from dellivery_tms import (
    TMSClient,
    TMSNotFoundError,
    TMSUnknownOutcomeError,
    TMSValidationError,
    WriteStatus,
)
from tests.fake_tms import FakeTMSServer

_FIXED_UTC = datetime(2026, 12, 23, 7, 0, 0, tzinfo=timezone.utc)


class IdempotencyTests(unittest.TestCase):
    def test_pre_send_sqlite_persistence_and_reuse_across_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "idem.db"
            observed_in_flight: list[tuple[str, str, str]] = []

            def inspect_db_during_request(method: str, path: str, headers: dict[str, str], _raw: str) -> None:
                if method == "POST" and path.endswith("/reattempt") and not observed_in_flight:
                    conn = sqlite3.connect(str(db_path))
                    rows = conn.execute(
                        "SELECT idempotency_key, status FROM idempotent_writes"
                    ).fetchall()
                    conn.close()
                    self.assertEqual(len(rows), 1)
                    observed_in_flight.append((rows[0][0], rows[0][1], headers["idempotency-key"]))

            server.on_request_callback = inspect_db_during_request
            server.fail_next("POST", "/v1/shipments/AWB10/reattempt", status=500, count=2)

            with TMSClient(
                server.base_url,
                api_key="key_idem_1",
                db_path=db_path,
                backoff_base=0.0,
                backoff_jitter=0.0,
                wall_clock_fn=lambda: _FIXED_UTC,
                sleep_fn=lambda _: None,
            ) as client:
                result = client.reattempt("AWB10", "2026-12-24", "morning", note="Call first", attempt_no=1)

            self.assertEqual(len(observed_in_flight), 1)
            db_key, db_status, wire_key = observed_in_flight[0]
            self.assertEqual(db_status, WriteStatus.PENDING.value)
            self.assertEqual(db_key, wire_key)
            self.assertEqual(result.idempotency_key, db_key)
            self.assertEqual(result.status, WriteStatus.CONFIRMED)
            self.assertEqual(result.attempts_count, 3)
            self.assertEqual(server.reattempt_count("AWB10"), 1)

            post_keys = [r.idempotency_key for r in server.requests if r.method == "POST"]
            self.assertEqual(len(post_keys), 3)
            self.assertEqual(set(post_keys), {db_key})

    def test_asking_twice_and_5_tuple_key_differentiation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "idem_tuple.db"
            with TMSClient(
                server.base_url,
                db_path=db_path,
                wall_clock_fn=lambda: _FIXED_UTC,
                sleep_fn=lambda _: None,
            ) as client:
                r1 = client.reattempt(
                    "AWB20", "2026-12-24", "morning", note="gate", attempt_no=1, api_key="tenant_a"
                )
                r2 = client.reattempt(
                    "AWB20", "2026-12-24", "morning", note="gate", attempt_no=1, api_key="tenant_a"
                )
                self.assertEqual(r1.idempotency_key, r2.idempotency_key)
                self.assertFalse(r1.replayed_from_cache)
                self.assertTrue(r2.replayed_from_cache)
                self.assertEqual(server.reattempt_count("AWB20"), 1)

                # Changing any dimension of (tenant, awb, attempt_no, action_type, body) -> new key
                diff_tenant = client.reattempt(
                    "AWB20", "2026-12-24", "morning", note="gate", attempt_no=1, api_key="tenant_b"
                )
                diff_awb = client.reattempt(
                    "AWB21", "2026-12-24", "morning", note="gate", attempt_no=1, api_key="tenant_a"
                )
                diff_attempt = client.reattempt(
                    "AWB20", "2026-12-24", "morning", note="gate", attempt_no=2, api_key="tenant_a"
                )
                diff_body = client.reattempt(
                    "AWB20", "2026-12-24", "evening", note="gate", attempt_no=1, api_key="tenant_a"
                )
                diff_action = client.opt_out("AWB20", attempt_no=1, api_key="tenant_a")

                keys = {
                    r1.idempotency_key,
                    diff_tenant.idempotency_key,
                    diff_awb.idempotency_key,
                    diff_attempt.idempotency_key,
                    diff_body.idempotency_key,
                    diff_action.idempotency_key,
                }
                self.assertEqual(len(keys), 6)

    def test_exhausted_retries_mark_unknown_and_resume_after_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "restart.db"
            server.fail_next("POST", "/v1/shipments/AWB30/reattempt", status=503, count=2)

            # First process instance exhausts retries -> UNKNOWN
            with TMSClient(
                server.base_url,
                api_key="key_restart",
                db_path=db_path,
                max_retries=1,
                backoff_base=0.0,
                backoff_jitter=0.0,
                wall_clock_fn=lambda: _FIXED_UTC,
                sleep_fn=lambda _: None,
            ) as client1:
                with self.assertRaises(TMSUnknownOutcomeError) as ctx:
                    client1.reattempt("AWB30", "2026-12-24", "afternoon", attempt_no=1)

                unknown_err = ctx.exception
                saved = client1.get_write_record(unknown_err.idempotency_key)
                self.assertIsNotNone(saved)
                self.assertEqual(saved.status, WriteStatus.UNKNOWN)
                self.assertEqual(len(client1.list_unknown_writes()), 1)

            # Simulated app restart: new client instance reading the same SQLite DB
            with TMSClient(
                server.base_url,
                api_key="key_restart",
                db_path=db_path,
                wall_clock_fn=lambda: _FIXED_UTC,
                sleep_fn=lambda _: None,
            ) as client2:
                self.assertEqual(len(client2.list_unknown_writes()), 1)
                resumed = client2.resume_write(unknown_err.idempotency_key)
                self.assertEqual(resumed.idempotency_key, unknown_err.idempotency_key)
                self.assertEqual(resumed.status, WriteStatus.CONFIRMED)
                self.assertEqual(client2.list_unknown_writes(), [])

                # Calling the same action again after restart also reuses the exact key
                again = client2.reattempt("AWB30", "2026-12-24", "afternoon", attempt_no=1)
                self.assertEqual(again.idempotency_key, unknown_err.idempotency_key)
                self.assertTrue(again.replayed_from_cache)

            self.assertEqual(server.reattempt_count("AWB30"), 1)
            all_keys = {r.idempotency_key for r in server.requests if r.method == "POST"}
            self.assertEqual(all_keys, {unknown_err.idempotency_key})

    def test_deterministic_4xx_marks_failed_definite_without_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            db_path = Path(tmpdir) / "failed_definite.db"
            with TMSClient(
                server.base_url,
                api_key="key_422",
                db_path=db_path,
                max_retries=3,
                wall_clock_fn=lambda: _FIXED_UTC,
                sleep_fn=lambda _: None,
            ) as client:
                with self.assertRaises(TMSValidationError):
                    client.update_address("AWB40", "Line 1", "Near Park", "Nowhere", "999999", attempt_no=1)

                # Must not have retried on 422
                post_reqs = [r for r in server.requests if r.method == "POST"]
                self.assertEqual(len(post_reqs), 1)
                rec = client.get_write_record(post_reqs[0].idempotency_key)
                self.assertIsNotNone(rec)
                self.assertEqual(rec.status, WriteStatus.FAILED_DEFINITE)

                # Missing shipment read raises TMSNotFoundError without retries
                with self.assertRaises(TMSNotFoundError):
                    client.get_shipment("MISSING")


if __name__ == "__main__":
    unittest.main()
