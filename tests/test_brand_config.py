"""Tests for per-brand config: tone, allowed actions/languages, safety invariants, bad configs, and DB upgrades."""

from __future__ import annotations

from datetime import datetime, timezone
import os
import sqlite3
import tempfile
import unittest

from dellivery_tms.client import TMSClient
from ndr_agent.brand_config import (
    BRAND_CONFIGS,
    DEFAULT_BRAND_CONFIG,
    BrandConfig,
    get_brand_config,
)
from ndr_agent.engine import (
    ACTION_PREPAID,
    ACTION_REATTEMPT,
    ACTION_RTO,
    ACTION_UPDATE_ADDRESS,
    STATE_CONFIRMED,
    STATE_NEEDS_OPS,
    STATE_OPTED_OUT,
    ConversationEngine,
)
from ndr_agent.llm import ExtractionResult
from ndr_agent.storage import PostgresAgentStore, SQLiteAgentStore
from tests.fake_tms import FakeTMSServer


FIXED_NOW_UTC = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)


class _BrandFakeLLM:
    def extract(self, masked_text: str, *, state: str, proposed_date=None, proposed_slot=None) -> ExtractionResult:
        low = masked_text.lower()
        if low.strip() in {"yes", "haan", "हाँ"}:
            return ExtractionResult(intent="confirm_yes")
        if "prepaid" in low or "online" in low:
            return ExtractionResult(intent="choose_prepaid")
        if "cancel" in low or "rto" in low:
            return ExtractionResult(intent="refuse_rto")
        if "tomorrow" in low or "kal" in low or "कल" in low:
            return ExtractionResult(intent="provide_slot", day_offset=1, slot="evening")
        return ExtractionResult(intent="question")


class BrandConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "brand_test.db")
        self.tms_server = FakeTMSServer()
        self.tms_server.start()
        self.tms_client = TMSClient(
            base_url=self.tms_server.base_url,
            db_path=self.db_path,
            max_rpm=5000,
            max_retries=1,
            backoff_base=0.01,
            backoff_jitter=0.0,
            timeout=1.0,
            wall_clock_fn=lambda: FIXED_NOW_UTC,
        )
        self.store = SQLiteAgentStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tms_client.close()
        self.tms_server.stop()
        self._tmpdir.cleanup()

    def test_only_examplebrand_in_default_registry_and_unlisted_matches_default(self) -> None:
        self.assertEqual(set(BRAND_CONFIGS.keys()), {"examplebrand"})
        self.assertEqual(get_brand_config("Wakefit"), DEFAULT_BRAND_CONFIG)
        self.assertEqual(get_brand_config("boAt"), DEFAULT_BRAND_CONFIG)
        self.assertEqual(get_brand_config(None), DEFAULT_BRAND_CONFIG)

        ex = get_brand_config("ExampleBrand")
        self.assertEqual(ex.tone, "formal")
        self.assertEqual(ex.allowed_actions, frozenset({"reattempt", "update_address"}))
        self.assertEqual(ex.allowed_languages, frozenset({"en", "hi"}))

    def test_bad_config_falls_back_to_default_and_logs_warning(self) -> None:
        bad_configs = {
            "badtone": {"tone": "sarcastic", "allowed_actions": ["reattempt"], "allowed_languages": ["en"]},
            "badact": {"tone": "formal", "allowed_actions": ["free_gift"], "allowed_languages": ["en"]},
            "emptylang": {"tone": "formal", "allowed_actions": ["reattempt"], "allowed_languages": []},
            "wrongtype": "not-a-dict",
        }
        for key in bad_configs:
            with self.assertLogs("ndr_agent.brand_config", level="WARNING") as cm:
                cfg = get_brand_config(key, configs=bad_configs)
            self.assertEqual(cfg, DEFAULT_BRAND_CONFIG)
            self.assertIn("falling back to default", cm.output[0])

    def test_formal_tone_allowed_languages_and_stop_always_works(self) -> None:
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_B1",
                "awb": "AWB_B1",
                "brand": "ExampleBrand",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "Asha", "phone": "9811111101", "preferred_language": "ta"},
                "address": {"line1": "12 MG Road", "city": "Mumbai", "pincode": "400001"},
            }
        ]
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=_BrandFakeLLM(),
            now_fn=lambda: FIXED_NOW_UTC,
        )
        # ExampleBrand allows only en/hi -> 'ta' falls back to 'en' with formal greeting
        start = engine.start_conversation(awb="AWB_B1", tms_api_key="k-b1")
        self.assertIn("Dear Customer", start["messages"][0]["text"])
        cid = start["conversation_id"]
        self.assertEqual(self.store.get_conversation(cid).language, "en")

        # Tamil reply must NOT switch language because 'ta' is disallowed
        r_ta = engine.handle_message(conversation_id=cid, text="நாளை காலை")
        self.assertEqual(self.store.get_conversation(cid).language, "en")

        # Hindi IS allowed -> switches to 'hi'
        engine.handle_message(conversation_id=cid, text="कल शाम")
        self.assertEqual(self.store.get_conversation(cid).language, "hi")

        # STOP always works and opts out in TMS
        r_stop = engine.handle_message(conversation_id=cid, text="STOP")
        self.assertEqual(self.store.get_conversation(cid).state, STATE_OPTED_OUT)
        self.assertIn("ऑप्ट-आउट", r_stop["messages"][0]["text"])

    def test_disallowed_actions_never_offered_and_route_to_ops_with_zero_writes(self) -> None:
        # 1. ExampleBrand disallows mark_rto and switch_payment_mode:
        # CUSTOMER_REFUSED must NOT offer RTO; COD_NOT_READY must NOT offer prepaid;
        # no_promise must NOT offer RTO.
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_REF",
                "awb": "AWB_REF",
                "brand": "ExampleBrand",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_REFUSED",
                "customer": {"name": "Amit", "phone": "9811111102", "preferred_language": "en"},
                "address": {"line1": "1 Road", "city": "Mumbai", "pincode": "400001"},
            },
            {
                "ndr_id": "NDR_COD",
                "awb": "AWB_COD",
                "brand": "ExampleBrand",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "COD_NOT_READY",
                "customer": {"name": "Bhavna", "phone": "9811111103", "preferred_language": "en"},
                "address": {"line1": "2 Road", "city": "Mumbai", "pincode": "400001"},
            },
        ]
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=_BrandFakeLLM(),
            now_fn=lambda: FIXED_NOW_UTC,
        )
        s_ref = engine.start_conversation(awb="AWB_REF", tms_api_key="k-ref")
        self.assertNotIn("RTO", s_ref["messages"][0]["text"])
        r_disc = engine.handle_message(conversation_id=s_ref["conversation_id"], text="give me a discount")
        self.assertNotIn("return", r_disc["messages"][0]["text"].lower())

        # Customer asks to cancel anyway -> goes to ops with zero TMS writes
        r_rto = engine.handle_message(conversation_id=s_ref["conversation_id"], text="cancel it")
        self.assertEqual(self.store.get_conversation(s_ref["conversation_id"]).state, STATE_NEEDS_OPS)
        self.assertTrue(self.store.get_conversation(s_ref["conversation_id"]).needs_ops)
        self.assertIn("ops team", r_rto["messages"][0]["text"].lower())

        s_cod = engine.start_conversation(awb="AWB_COD", tms_api_key="k-cod")
        self.assertNotIn("prepaid", s_cod["messages"][0]["text"].lower())
        r_pre = engine.handle_message(conversation_id=s_cod["conversation_id"], text="pay online")
        self.assertEqual(self.store.get_conversation(s_cod["conversation_id"]).state, STATE_NEEDS_OPS)
        self.assertEqual([r for r in self.tms_server.requests if r.method == "POST"], [])

    def test_address_update_and_followup_reattempt_checked_separately(self) -> None:
        custom_brands = {
            "addr_only_brand": BrandConfig(
                tone="friendly",
                allowed_actions=frozenset({ACTION_UPDATE_ADDRESS}),
                allowed_languages=frozenset({"en"}),
            )
        }
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_ADDR_SEP",
                "awb": "AWB_ADDR_SEP",
                "brand": "addr_only_brand",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "ADDRESS_ISSUE",
                "customer": {"name": "Chetan", "phone": "9811111104", "preferred_language": "en"},
                "address": {"line1": "Old", "city": "Mumbai", "pincode": "400001"},
            }
        ]
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=_BrandFakeLLM(),
            now_fn=lambda: FIXED_NOW_UTC,
            brand_configs=custom_brands,
        )
        cid = engine.start_conversation(awb="AWB_ADDR_SEP", tms_api_key="k-addr")["conversation_id"]
        engine.handle_message(conversation_id=cid, text="Flat 10B MG Road, Near Metro, 400001")
        r_conf = engine.handle_message(conversation_id=cid, text="yes")

        # Address update succeeded, but reattempt is disallowed -> flagged for ops with zero reattempt writes!
        self.assertIn("saved", r_conf["messages"][0]["text"].lower())
        self.assertIn("ops team", r_conf["messages"][0]["text"].lower())
        conv = self.store.get_conversation(cid)
        self.assertEqual(conv.state, STATE_NEEDS_OPS)
        self.assertTrue(conv.needs_ops)
        writes = [r.path for r in self.tms_server.requests if r.method == "POST"]
        self.assertEqual(writes, ["/v1/shipments/AWB_ADDR_SEP/address"])

    def test_db_upgrades_from_main_schema_on_sqlite_and_postgres_without_locking(self) -> None:
        # 1. SQLite upgrade from main schema (no 'brand' column)
        sq_path = os.path.join(self._tmpdir.name, "main_sq.db")
        sq = sqlite3.connect(sq_path)
        sq.executescript(
            """
            CREATE TABLE opted_out_phones (phone_hash TEXT PRIMARY KEY, awb TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE conversations (
                conversation_id TEXT PRIMARY KEY, awb TEXT NOT NULL, attempt_no INTEGER NOT NULL,
                phone_hash TEXT NOT NULL, state TEXT NOT NULL, language TEXT NOT NULL DEFAULT 'en',
                reason_code TEXT NOT NULL DEFAULT 'CUSTOMER_NOT_REACHABLE', pending_action TEXT,
                proposed_date TEXT, proposed_slot TEXT, proposed_line1 TEXT, proposed_landmark TEXT,
                proposed_city TEXT, proposed_pincode TEXT, proposed_rto_reason TEXT,
                ndr_city TEXT, ndr_pincode TEXT, ndr_attempted_at TEXT, idempotency_key TEXT,
                action_fingerprint TEXT, needs_ops INTEGER NOT NULL DEFAULT 0,
                human_takeover INTEGER NOT NULL DEFAULT 0, last_customer_reply_at TEXT,
                chat_token TEXT, started_by TEXT NOT NULL DEFAULT 'eval',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE outreach_jobs (
                awb TEXT NOT NULL, attempt_no INTEGER NOT NULL, conversation_id TEXT,
                phone_hash TEXT NOT NULL, status TEXT NOT NULL, initial_sent_at TEXT NOT NULL,
                reminder_sent_at TEXT, ops_flagged_at TEXT, voice_called_at TEXT,
                PRIMARY KEY (awb, attempt_no)
            );
            CREATE TABLE conversation_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE shipment_events (id INTEGER PRIMARY KEY AUTOINCREMENT, awb TEXT NOT NULL, conversation_id TEXT, event_type TEXT NOT NULL, details_json TEXT NOT NULL, created_at TEXT NOT NULL);
            """
        )
        sq.execute(
            "INSERT INTO conversations (conversation_id, awb, attempt_no, phone_hash, state, created_at, updated_at) VALUES ('c-old', 'AWB_OLD', 1, 'h', 'AWAITING_SLOT', '2026-12-23T08:00:00Z', '2026-12-23T08:00:00Z')"
        )
        sq.commit()
        sq.close()

        upgraded_sq = SQLiteAgentStore(sq_path)
        self.assertEqual(upgraded_sq.get_conversation("c-old").brand, "")
        upgraded_sq.close()

        # 2. Postgres upgrade from main schema (with lock_timeout verified)
        pg_backing = sqlite3.connect(":memory:")
        pg_backing.row_factory = sqlite3.Row
        pg_backing.executescript(
            """
            CREATE TABLE opted_out_phones (phone_hash TEXT PRIMARY KEY, awb TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE conversations (
                conversation_id TEXT PRIMARY KEY, awb TEXT NOT NULL, attempt_no INTEGER NOT NULL,
                phone_hash TEXT NOT NULL, state TEXT NOT NULL, language TEXT NOT NULL DEFAULT 'en',
                reason_code TEXT NOT NULL DEFAULT 'CUSTOMER_NOT_REACHABLE', pending_action TEXT,
                proposed_date TEXT, proposed_slot TEXT, proposed_line1 TEXT, proposed_landmark TEXT,
                proposed_city TEXT, proposed_pincode TEXT, proposed_rto_reason TEXT,
                ndr_city TEXT, ndr_pincode TEXT, ndr_attempted_at TEXT, idempotency_key TEXT,
                action_fingerprint TEXT, needs_ops INTEGER NOT NULL DEFAULT 0,
                human_takeover INTEGER NOT NULL DEFAULT 0, last_customer_reply_at TEXT,
                chat_token TEXT, started_by TEXT NOT NULL DEFAULT 'eval',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE outreach_jobs (
                awb TEXT NOT NULL, attempt_no INTEGER NOT NULL, conversation_id TEXT,
                phone_hash TEXT NOT NULL, status TEXT NOT NULL, initial_sent_at TEXT NOT NULL,
                reminder_sent_at TEXT, ops_flagged_at TEXT, voice_called_at TEXT,
                PRIMARY KEY (awb, attempt_no)
            );
            """
        )
        pg_backing.execute(
            "INSERT INTO conversations (conversation_id, awb, attempt_no, phone_hash, state, created_at, updated_at) VALUES ('pg-old', 'AWB_PG', 1, 'h', 'AWAITING_SLOT', '2026-12-23T08:00:00Z', '2026-12-23T08:00:00Z')"
        )
        pg_backing.commit()
        executed_sql: list[str] = []

        class _FakeCur:
            def __init__(self) -> None:
                self._rows: list = []

            def execute(self, sql: str, params=()):
                s = " ".join(sql.split())
                executed_sql.append(s)
                if s.startswith("SET LOCAL lock_timeout") or s.startswith("SET lock_timeout"):
                    return
                if "ADD COLUMN IF NOT EXISTS" in s:
                    tbl = s.split("ALTER TABLE ", 1)[1].split()[0]
                    col = s.split("ADD COLUMN IF NOT EXISTS ", 1)[1].split()[0]
                    existing = {r[1] for r in pg_backing.execute(f"PRAGMA table_info({tbl})").fetchall()}
                    if col in existing:
                        return
                    s = s.replace("ADD COLUMN IF NOT EXISTS ", "ADD COLUMN ")
                s = s.replace("%s", "?").replace("FOR UPDATE", "").replace("SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT").replace("BOOLEAN NOT NULL DEFAULT FALSE", "INTEGER NOT NULL DEFAULT 0")
                cur = pg_backing.execute(s, params)
                self._rows = [dict(r) for r in cur.fetchall()] if cur.description else []

            def fetchone(self):
                return self._rows[0] if self._rows else None

            def fetchall(self):
                return list(self._rows)

        class _FakeConn:
            def cursor(self):
                return _FakeCur()

            def commit(self):
                pg_backing.commit()

            def rollback(self):
                pg_backing.rollback()

            def close(self):
                pg_backing.close()

        pg_store = PostgresAgentStore("postgresql://fake/brand", connect_fn=lambda _: _FakeConn(), lock_timeout_ms=3000)
        self.assertTrue(any("SET LOCAL lock_timeout = '3000ms'" in q for q in executed_sql))
        self.assertEqual(pg_store.get_conversation("pg-old").brand, "")
        pg_store.close()
