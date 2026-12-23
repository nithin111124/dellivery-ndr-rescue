"""Security tests proving raw API keys never enter SQLite or DEBUG logs."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
import tempfile
import unittest

from dellivery_tms import TMSClient, TMSUnknownOutcomeError, TMSValidationError, hash_api_key
from tests.fake_tms import FakeTMSServer

_FIXED_UTC = datetime(2026, 12, 23, 7, 0, 0, tzinfo=timezone.utc)


class _MemoryLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


class SecurityTests(unittest.TestCase):
    def test_raw_api_keys_never_appear_in_sqlite_or_debug_logs_or_errors(self) -> None:
        secret_a = "dlv_live_secret_alpha_9988776655"
        secret_b = "dlv_live_secret_beta_1122334455"

        handler = _MemoryLogHandler()
        root_logger = logging.getLogger()
        prev_level = root_logger.level
        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(handler)

        try:
            with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
                db_path = Path(tmpdir) / "sec.db"
                server.fail_next("POST", "/v1/shipments/AWB_SEC_1/reattempt", status=500, count=2)
                # Inject a 422 response that echoes back the Bearer header to verify error scrubbing
                server.fail_next(
                    "POST",
                    "/v1/shipments/AWB_SEC_2/reattempt",
                    status=422,
                    count=1,
                    body={"error": f"bad request for Bearer {secret_b}"},
                )

                with TMSClient(
                    server.base_url,
                    api_key=secret_a,
                    db_path=db_path,
                    max_retries=1,
                    backoff_base=0.0,
                    backoff_jitter=0.0,
                    wall_clock_fn=lambda: _FIXED_UTC,
                    sleep_fn=lambda _: None,
                ) as client:
                    # 1. Tenant creation returns a key but must NOT store/log it
                    tenant = client.create_sandbox_tenant("sec_tenant")
                    created_key = tenant["api_key"]

                    # 2. Normal read
                    client.list_ndr(page=1, per_page=2)

                    # 3. Failing write -> UNKNOWN
                    with self.assertRaises(TMSUnknownOutcomeError) as unk_ctx:
                        client.reattempt("AWB_SEC_1", "2026-12-24", "morning")
                    self.assertNotIn(secret_a, str(unk_ctx.exception))

                    # 4. Resume -> CONFIRMED
                    client.resume_write(unk_ctx.exception.idempotency_key)

                    # 5. Per-request secret_b 422 error -> scrubbed
                    with self.assertRaises(TMSValidationError) as val_ctx:
                        client.reattempt("AWB_SEC_2", "2026-12-24", "afternoon", api_key=secret_b)
                    self.assertNotIn(secret_b, str(val_ctx.exception))

                    # 6. repr(client) never leaks secret
                    self.assertNotIn(secret_a, repr(client))
                    self.assertNotIn(secret_b, repr(client))

                # Inspect every SQLite row
                conn = sqlite3.connect(str(db_path))
                rows = conn.execute("SELECT * FROM idempotent_writes").fetchall()
                col_names = [desc[0] for desc in conn.execute("SELECT * FROM idempotent_writes").description]
                conn.close()

                self.assertEqual(len(rows), 2)
                tenant_idx = col_names.index("tenant_key")
                for row in rows:
                    self.assertTrue(str(row[tenant_idx]).startswith("sha256:"))
                    joined = " ".join(str(v) for v in row)
                    for secret in (secret_a, secret_b, created_key):
                        self.assertNotIn(secret, joined)

                self.assertIn(hash_api_key(secret_a), [r[tenant_idx] for r in rows])
                self.assertIn(hash_api_key(secret_b), [r[tenant_idx] for r in rows])

                # Inspect raw SQLite file bytes (+ WAL/SHM if present)
                for suffix in ("", "-wal", "-shm"):
                    candidate = Path(f"{db_path}{suffix}")
                    if candidate.exists():
                        raw_bytes = candidate.read_bytes()
                        for secret in (secret_a, secret_b, created_key):
                            self.assertNotIn(secret.encode("utf-8"), raw_bytes)

                # Inspect all captured DEBUG logs
                all_logs = "\n".join(handler.lines)
                self.assertTrue(len(handler.lines) > 0)
                for secret in (secret_a, secret_b, created_key):
                    self.assertNotIn(secret, all_logs)
        finally:
            root_logger.removeHandler(handler)
            root_logger.setLevel(prev_level)


if __name__ == "__main__":
    unittest.main()
