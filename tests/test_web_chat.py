"""Offline tests for WhatsApp-style web chat, ops takeover/release, and unambiguous fallback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import os
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from dellivery_tms import TMSClient
from dellivery_tms.security import redact_secrets
from ndr_agent.app import create_app
from ndr_agent.engine import MAX_MESSAGE_LENGTH, ConversationEngine
from ndr_agent.llm import ExtractionResult, LLMExtractionError, LLMRateLimitError
from ndr_agent.outreach import OutreachWorker
from ndr_agent.storage import SQLiteAgentStore
from tests.fake_tms import FakeTMSServer

FIXED_NOW_UTC = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)


class SimpleFakeLLM:
    def extract(self, masked_text: str, *, state: str, proposed_date=None, proposed_slot=None) -> ExtractionResult:
        low = masked_text.lower()
        if "tomorrow" in low and "evening" in low:
            return ExtractionResult(intent="provide_slot", day_offset=1, slot="evening")
        if "yes" in low or "ok" in low:
            return ExtractionResult(intent="confirm_yes")
        return ExtractionResult(intent="question")


class DownLLM:
    def extract(self, *args, **kwargs):
        raise LLMRateLimitError("429 down")


class WebChatTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "webchat.db"
        self.tms_server = FakeTMSServer()
        self.tms_server.start()
        self.clock = [FIXED_NOW_UTC]
        self.tms_client = TMSClient(
            self.tms_server.base_url,
            db_path=self.db_path,
            max_rpm=5000,
            max_retries=1,
            backoff_base=0.01,
            backoff_jitter=0.0,
            timeout=1.0,
            wall_clock_fn=lambda: self.clock[0],
        )
        self.store = SQLiteAgentStore(self.db_path)

    def tearDown(self) -> None:
        self.tms_client.close()
        self.store.close()
        self.tms_server.stop()
        self.tmpdir.cleanup()

    def test_web_chat_link_ops_takeover_release_double_send_length_and_xss(self) -> None:
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_WC_1",
                "awb": "AWB_WC_1",
                "brand": "Wakefit",
                "status": "open",
                "attempt_no": 1,
                "attempted_at": self.clock[0].isoformat(),
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "A", "phone": "9811100011", "preferred_language": "en"},
                "address": {"line1": "10 St", "city": "Pune", "pincode": "411001"},
            }
        ]
        # Start via outreach so it has opening message + reminder + outreach started_by
        worker = OutreachWorker(
            tms_client=self.tms_client,
            store=self.store,
            api_key_fn=lambda: "outreach-env-key",
            now_fn=lambda: self.clock[0],
            reminder_wait_seconds=60,
        )
        worker.run_once()
        self.clock[0] += timedelta(seconds=61)
        worker.run_once()  # sends 1 reminder

        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=SimpleFakeLLM(),
            now_fn=lambda: self.clock[0],
        )
        app = create_app(engine=engine, store=self.store, eval_hooks_enabled=True, ops_password="ops-pw")

        prev_tms_env = os.environ.get("TMS_API_KEY")
        os.environ["TMS_API_KEY"] = "outreach-env-key"
        try:
            with TestClient(app) as client:
                # 0. Health check works without auth
                r_health = client.get("/health")
                self.assertEqual(r_health.status_code, 200)
                self.assertEqual(r_health.json(), {"status": "ok"})

                # 1. Ops chat-link route requires OPS_PASSWORD
                self.assertEqual(client.get("/api/ops/shipments/AWB_WC_1/chat-link").status_code, 401)
                r_link = client.get("/api/ops/shipments/AWB_WC_1/chat-link", auth=("ops", "ops-pw"))
                self.assertEqual(r_link.status_code, 200)
                chat_url = r_link.json()["chat_url"]
                cid = r_link.json()["conversation_id"]
                token = chat_url.split("/c/")[1]
                self.assertGreaterEqual(len(token), 32)

                # Chat token is redacted in log scrubbing
                self.assertEqual(redact_secrets(f"GET {chat_url}/messages 200"), "GET /c/[REDACTED]/messages 200")

                # 2. Unknown token -> 404
                self.assertEqual(client.get("/c/nonexistent-token-123").status_code, 404)

                # 3. HTML page is mobile-friendly and uses textContent (no innerHTML)
                r_html = client.get(chat_url)
                self.assertEqual(r_html.status_code, 200)
                self.assertIn("viewport", r_html.text)
                self.assertIn("textContent", r_html.text)
                self.assertNotIn("innerHTML", r_html.text)

                # 4. Opening message + reminder are visible
                msgs = client.get(f"{chat_url}/messages").json()["messages"]
                self.assertEqual(len(msgs), 2)
                self.assertEqual([m["role"] for m in msgs], ["assistant", "assistant"])

                # 5. Message length limit enforced
                r_long = client.post(f"{chat_url}/messages", json={"text": "x" * (MAX_MESSAGE_LENGTH + 1)})
                self.assertEqual(r_long.status_code, 400)

                # 6. Double-send with same client_msg_id is ignored
                r_m1 = client.post(
                    f"{chat_url}/messages",
                    json={"text": "<script>alert(1)</script> tomorrow evening", "client_msg_id": "msg-uuid-1"},
                )
                self.assertEqual(r_m1.status_code, 200)
                self.assertEqual(len(r_m1.json()["messages"]), 1)

                r_dup = client.post(
                    f"{chat_url}/messages",
                    json={"text": "<script>alert(1)</script> tomorrow evening", "client_msg_id": "msg-uuid-1"},
                )
                self.assertEqual(r_dup.status_code, 200)
                self.assertTrue(r_dup.json().get("duplicate_ignored"))

                # 7. Ops takeover: bot stays silent & writes nothing to TMS
                self.assertEqual(client.post(f"/api/ops/conversations/{cid}/takeover", auth=("ops", "ops-pw")).status_code, 200)
                r_ops_msg = client.post(
                    f"/api/ops/conversations/{cid}/messages",
                    auth=("ops", "ops-pw"),
                    json={"text": "Hi, Rajesh from ops here!"},
                )
                self.assertEqual(r_ops_msg.status_code, 200)

                r_cust_during_takeover = client.post(
                    f"{chat_url}/messages",
                    json={"text": "yes", "client_msg_id": "msg-uuid-2"},
                )
                self.assertEqual(r_cust_during_takeover.status_code, 200)
                self.assertEqual(r_cust_during_takeover.json()["messages"], [])
                self.assertEqual(self.tms_server.reattempt_count("AWB_WC_1"), 0)

                # All 3 roles (assistant, customer, ops) appear in messages
                roles = [m["role"] for m in client.get(f"{chat_url}/messages").json()["messages"]]
                self.assertIn("assistant", roles)
                self.assertIn("customer", roles)
                self.assertIn("ops", roles)

                # 8. Ops release: bot resumes and "yes" confirms booking
                self.assertEqual(client.post(f"/api/ops/conversations/{cid}/release", auth=("ops", "ops-pw")).status_code, 200)
                r_after_release = client.post(
                    f"{chat_url}/messages",
                    json={"text": "yes", "client_msg_id": "msg-uuid-3"},
                )
                self.assertEqual(r_after_release.status_code, 200)
                self.assertIn("booked", r_after_release.json()["messages"][0]["text"].lower())
                self.assertEqual(self.tms_server.reattempt_count("AWB_WC_1"), 1)
        finally:
            if prev_tms_env is None:
                os.environ.pop("TMS_API_KEY", None)
            else:
                os.environ["TMS_API_KEY"] = prev_tms_env

    def test_eval_chat_never_falls_back_to_env_tms_key(self) -> None:
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_EV_ISO",
                "awb": "AWB_EV_ISO",
                "brand": "Plum",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "B", "phone": "9822200011", "preferred_language": "en"},
                "address": {"line1": "10 St", "city": "Pune", "pincode": "411001"},
            }
        ]
        engine1 = ConversationEngine(tms_client=self.tms_client, store=self.store, llm=SimpleFakeLLM(), now_fn=lambda: self.clock[0])
        cid = engine1.start_conversation(awb="AWB_EV_ISO", tms_api_key="eval-only-key")["conversation_id"]
        token = self.store.get_conversation(cid).chat_token

        # Simulate restart with new engine (in-memory _api_keys empty) while TMS_API_KEY is set in env
        engine2 = ConversationEngine(tms_client=self.tms_client, store=self.store, llm=SimpleFakeLLM(), now_fn=lambda: self.clock[0])
        app2 = create_app(engine=engine2, store=self.store, eval_hooks_enabled=True, ops_password="ops-pw")
        prev_tms_env = os.environ.get("TMS_API_KEY")
        os.environ["TMS_API_KEY"] = "should-not-be-used-for-eval"
        try:
            with TestClient(app2) as client:
                r = client.post(f"/c/{token}/messages", json={"text": "tomorrow evening"})
                self.assertEqual(r.status_code, 409)
        finally:
            if prev_tms_env is None:
                os.environ.pop("TMS_API_KEY", None)
            else:
                os.environ["TMS_API_KEY"] = prev_tms_env

    def test_unambiguous_fallback_when_gemini_down_all_4_languages_and_ambiguous_rejected(self) -> None:
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=DownLLM(),
            now_fn=lambda: self.clock[0],
        )

        # 1. Unambiguous replies work in all 4 languages even when Gemini is down
        lang_cases = [
            ("en", "tomorrow morning", "yes"),
            ("hinglish", "kal subah", "haan"),
            ("hi", "परसों शाम", "हाँ"),
            ("ta", "நாளை காலை", "சரி"),
        ]
        for idx, (lang, slot_msg, yes_msg) in enumerate(lang_cases):
            awb = f"AWB_FB_{lang}"
            self.tms_server.ndr_items = [
                {
                    "ndr_id": f"NDR_FB_{idx}",
                    "awb": awb,
                    "brand": "boAt",
                    "status": "open",
                    "attempt_no": 1,
                    "reason_code": "CUSTOMER_NOT_REACHABLE",
                    "customer": {"name": "U", "phone": f"986660000{idx}", "preferred_language": None if lang == "hinglish" else lang},
                    "address": {"line1": "10 St", "city": "Pune", "pincode": "411001"},
                }
            ]
            cid = engine.start_conversation(awb=awb, tms_api_key="fb-key")["conversation_id"]
            r1 = engine.handle_message(conversation_id=cid, text=slot_msg)
            self.assertEqual(self.tms_server.reattempt_count(awb), 0)
            self.assertTrue(len(r1["messages"][0]["text"]) > 0)
            engine.handle_message(conversation_id=cid, text=yes_msg)
            self.assertEqual(self.tms_server.reattempt_count(awb), 1)

        # 2. Ambiguous or negated replies must NOT be guessed -> ask again, write nothing
        awb_amb = "AWB_FB_AMB"
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_FB_AMB",
                "awb": awb_amb,
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_REFUSED",
                "customer": {"name": "U", "phone": "9866699999", "preferred_language": "en"},
                "address": {"line1": "10 St", "city": "Pune", "pincode": "411001"},
            }
        ]
        for msg in ("Don't cancel", "not tomorrow", "tomorrow or Friday", "morning or evening"):
            cid_a = engine.start_conversation(awb=awb_amb, tms_api_key="fb-key")["conversation_id"]
            r_a = engine.handle_message(conversation_id=cid_a, text=msg)
            self.assertEqual(self.tms_server.reattempt_count(awb_amb), 0)
            self.assertIn("couldn't process", r_a["messages"][0]["text"].lower())


    def test_upgrades_a899c0e_schema_without_dropping_data_or_breaking_null_chat_tokens(self) -> None:
        import sqlite3
        from ndr_agent.storage import PostgresAgentStore

        a899c0e_sql = """
        CREATE TABLE opted_out_phones (
            phone_hash TEXT PRIMARY KEY,
            awb        TEXT NOT NULL,
            reason     TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE conversations (
            conversation_id     TEXT PRIMARY KEY,
            awb                 TEXT NOT NULL,
            attempt_no          INTEGER NOT NULL,
            phone_hash          TEXT NOT NULL,
            state               TEXT NOT NULL,
            language            TEXT NOT NULL DEFAULT 'en',
            reason_code         TEXT NOT NULL DEFAULT 'CUSTOMER_NOT_REACHABLE',
            pending_action      TEXT,
            proposed_date       TEXT,
            proposed_slot       TEXT,
            proposed_line1      TEXT,
            proposed_landmark   TEXT,
            proposed_city       TEXT,
            proposed_pincode    TEXT,
            proposed_rto_reason TEXT,
            ndr_city            TEXT,
            ndr_pincode         TEXT,
            idempotency_key     TEXT,
            action_fingerprint  TEXT,
            needs_ops           INTEGER NOT NULL DEFAULT 0,
            human_takeover      INTEGER NOT NULL DEFAULT 0,
            last_customer_reply_at TEXT,
            created_at          TEXT NOT NULL,
            updated_at          TEXT NOT NULL
        );
        CREATE TABLE conversation_messages (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role            TEXT NOT NULL,
            content         TEXT NOT NULL,
            created_at      TEXT NOT NULL
        );
        CREATE TABLE shipment_events (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            awb             TEXT NOT NULL,
            conversation_id TEXT,
            event_type      TEXT NOT NULL,
            details_json    TEXT NOT NULL,
            created_at      TEXT NOT NULL
        );
        CREATE TABLE outreach_jobs (
            awb              TEXT NOT NULL,
            attempt_no       INTEGER NOT NULL,
            conversation_id  TEXT,
            phone_hash       TEXT NOT NULL,
            status           TEXT NOT NULL,
            initial_sent_at  TEXT NOT NULL,
            reminder_sent_at TEXT,
            ops_flagged_at   TEXT,
            PRIMARY KEY (awb, attempt_no)
        );
        """
        legacy_db = Path(self.tmpdir.name) / "legacy_a899c0e.db"
        conn = sqlite3.connect(legacy_db)
        conn.executescript(a899c0e_sql)
        conn.execute(
            """
            INSERT INTO conversations (
                conversation_id, awb, attempt_no, phone_hash, state, created_at, updated_at
            ) VALUES ('cid-legacy-1', 'AWB_LEG_1', 1, 'sha256:p1', 'CONFIRMED', '2026-12-23T00:00:00Z', '2026-12-23T00:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO conversations (
                conversation_id, awb, attempt_no, phone_hash, state, created_at, updated_at
            ) VALUES ('cid-legacy-2', 'AWB_LEG_2', 1, 'sha256:p2', 'AWAITING_SLOT', '2026-12-23T00:00:00Z', '2026-12-23T00:00:00Z')
            """
        )
        conn.commit()
        conn.close()

        # Re-open with new SQLiteAgentStore -> must migrate cleanly without dropping rows
        migrated_sqlite = SQLiteAgentStore(legacy_db)
        rec1 = migrated_sqlite.get_conversation("cid-legacy-1")
        rec2 = migrated_sqlite.get_conversation("cid-legacy-2")
        self.assertIsNotNone(rec1)
        self.assertIsNotNone(rec2)
        self.assertEqual(rec1.chat_token, "")
        self.assertEqual(rec1.started_by, "eval")
        self.assertIsNone(migrated_sqlite.get_conversation_by_token(""))
        new_rec = migrated_sqlite.create_conversation(
            conversation_id="cid-new-1",
            awb="AWB_NEW_1",
            attempt_no=1,
            phone_hash="sha256:p3",
            state="AWAITING_SLOT",
        )
        self.assertGreaterEqual(len(new_rec.chat_token), 32)
        migrated_sqlite.close()

        # Also verify PostgresAgentStore migration against an a899c0e Postgres-like DB
        class FakePgCursor:
            def __init__(self, c):
                self._c = c
                self._rows = []

            def execute(self, sql, params=()):
                if sql.strip().upper().startswith("SET LOCAL LOCK_TIMEOUT"):
                    return
                if "ADD COLUMN IF NOT EXISTS" in sql:
                    # Parse column name & check if exists in SQLite
                    col = sql.split("ADD COLUMN IF NOT EXISTS ", 1)[1].split()[0]
                    existing = {r[1] for r in self._c.execute("PRAGMA table_info(conversations)").fetchall()}
                    if col in existing:
                        return
                    sql = sql.replace("ADD COLUMN IF NOT EXISTS ", "ADD COLUMN ")
                s = sql.replace("%s", "?").replace("FOR UPDATE", "")
                s = s.replace("SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
                s = s.replace("BOOLEAN NOT NULL DEFAULT FALSE", "INTEGER NOT NULL DEFAULT 0")
                cur = self._c.execute(s, params)
                self._rows = [dict(r) for r in cur.fetchall()] if cur.description else []

            def fetchone(self):
                return self._rows[0] if self._rows else None

            def fetchall(self):
                return list(self._rows)

        class FakePgConn:
            def __init__(self):
                self._c = sqlite3.connect(":memory:", check_same_thread=False)
                self._c.row_factory = sqlite3.Row
                self._c.executescript(a899c0e_sql)
                self._c.execute(
                    "INSERT INTO conversations (conversation_id, awb, attempt_no, phone_hash, state, created_at, updated_at) "
                    "VALUES ('pg-leg-1', 'AWB_PG_1', 1, 'sha256:pg1', 'CONFIRMED', '2026-12-23T00:00:00Z', '2026-12-23T00:00:00Z')"
                )
                self._c.commit()

            def cursor(self):
                return FakePgCursor(self._c)

            def commit(self):
                self._c.commit()

            def rollback(self):
                self._c.rollback()

            def close(self):
                self._c.close()

        pg_store = PostgresAgentStore("postgresql://fake/legacy", connect_fn=lambda _: FakePgConn())
        self.assertIsNotNone(pg_store.get_conversation("pg-leg-1"))
        self.assertIsNone(pg_store.get_conversation_by_token(""))
        pg_store.close()


    def test_postgres_reads_commit_lock_timeout_and_outreach_mid_request_shutdown(self) -> None:
        import sqlite3
        from dellivery_tms.storage import PostgresIdempotencyStore
        from ndr_agent.storage import PostgresAgentStore

        class TrackingPgCursor:
            def __init__(self, conn_obj):
                self._conn_obj = conn_obj
                self._rows = []

            def execute(self, sql, params=()):
                self._conn_obj.executed.append(sql.strip())
                if sql.strip().upper().startswith("SET LOCAL LOCK_TIMEOUT"):
                    return
                if "ADD COLUMN IF NOT EXISTS" in sql:
                    tbl = sql.split("ALTER TABLE ", 1)[1].split()[0]
                    col = sql.split("ADD COLUMN IF NOT EXISTS ", 1)[1].split()[0]
                    existing = {r[1] for r in self._conn_obj._c.execute(f"PRAGMA table_info({tbl})").fetchall()}
                    if col in existing:
                        return
                    sql = sql.replace("ADD COLUMN IF NOT EXISTS ", "ADD COLUMN ")
                s = sql.replace("%s", "?").replace("FOR UPDATE", "")
                s = s.replace("SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
                s = s.replace("BOOLEAN NOT NULL DEFAULT FALSE", "INTEGER NOT NULL DEFAULT 0")
                if "RETURNING *" in s:
                    s = s.replace("RETURNING *", "")
                    cur = self._conn_obj._c.execute(s, params)
                    self._rows = [dict(self._conn_obj._c.execute("SELECT * FROM shipment_events WHERE id = ?", (cur.lastrowid,)).fetchone())]
                    return
                cur = self._conn_obj._c.execute(s, params)
                self._rows = [dict(r) for r in cur.fetchall()] if cur.description else []

            def fetchone(self):
                return self._rows[0] if self._rows else None

            def fetchall(self):
                return list(self._rows)

        class TrackingPgConn:
            def __init__(self):
                self._c = sqlite3.connect(":memory:", check_same_thread=False)
                self._c.row_factory = sqlite3.Row
                self.commits = 0
                self.rollbacks = 0
                self.executed: list[str] = []

            def cursor(self):
                return TrackingPgCursor(self)

            def commit(self):
                self.commits += 1
                self._c.commit()

            def rollback(self):
                self.rollbacks += 1
                self._c.rollback()

            def close(self):
                self._c.close()

        conn_agent = TrackingPgConn()
        pg_agent = PostgresAgentStore("postgresql://fake/t1", connect_fn=lambda _: conn_agent, lock_timeout_ms=3000)
        self.assertTrue(any("SET LOCAL lock_timeout = '3000ms'" in s for s in conn_agent.executed))
        base_commits = conn_agent.commits

        # Every read method must commit its transaction (never stay idle in transaction)
        pg_agent.is_phone_opted_out("sha256:none")
        pg_agent.get_conversation("none")
        pg_agent.get_conversation_by_token("none-tok")
        pg_agent.get_latest_conversation_by_awb("NONE")
        pg_agent.list_messages("none")
        pg_agent.get_shipment_timeline("NONE")
        pg_agent.list_active_outreach_jobs()
        self.assertEqual(conn_agent.commits, base_commits + 7)
        pg_agent.close()

        conn_idem = TrackingPgConn()
        pg_idem = PostgresIdempotencyStore("postgresql://fake/t2", connect_fn=lambda _: conn_idem, lock_timeout_ms=2500)
        self.assertTrue(any("SET LOCAL lock_timeout = '2500ms'" in s for s in conn_idem.executed))
        idem_base = conn_idem.commits
        pg_idem.get_write_record("none")
        pg_idem.list_unknown_writes()
        self.assertEqual(conn_idem.commits, idem_base + 2)
        pg_idem.close()

        # Lock timeout during migration raises clear RuntimeError and rolls back
        class LockFailConn(TrackingPgConn):
            def cursor(self):
                outer = self

                class FailCur(TrackingPgCursor):
                    def execute(self, sql, params=()):
                        if "ALTER TABLE" in sql:
                            raise RuntimeError("canceling statement due to lock timeout")
                        return super().execute(sql, params)

                return FailCur(outer)

        fail_conn = LockFailConn()
        with self.assertRaises(RuntimeError) as ctx:
            PostgresAgentStore("postgresql://fake/fail", connect_fn=lambda _: fail_conn, lock_timeout_ms=1000)
        self.assertIn("lock_timeout=1000ms", str(ctx.exception))
        self.assertGreaterEqual(fail_conn.rollbacks, 1)

        # OutreachWorker.stop() finishes cleanly while mid-request across multiple pages
        import threading
        self.tms_server.ndr_items = [
            {
                "ndr_id": f"NDR_SD_{i}",
                "awb": f"AWB_SD_{i}",
                "brand": "Wakefit",
                "status": "open",
                "attempt_no": 1,
                "attempted_at": self.clock[0].isoformat(),
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "S", "phone": f"989990{i:04d}", "preferred_language": "en"},
                "address": {"line1": "1 St", "city": "Pune", "pincode": "411001"},
            }
            for i in range(110)  # 3 pages at per_page=50
        ]
        page1_seen = threading.Event()
        pages_fetched = []

        def on_req(method, path, headers, body):
            if method == "GET" and path.startswith("/v1/ndr"):
                pages_fetched.append(path)
                page1_seen.set()

        self.tms_server.on_request_callback = on_req
        worker = OutreachWorker(
            tms_client=self.tms_client,
            store=self.store,
            api_key_fn=lambda: "k-shutdown",
            now_fn=lambda: self.clock[0],
            poll_interval_seconds=60.0,
            reserve_for_live=0,
        )
        worker.start()
        self.assertTrue(page1_seen.wait(timeout=3.0))
        worker.stop(timeout=3.0)
        self.assertIsNone(worker._thread)
