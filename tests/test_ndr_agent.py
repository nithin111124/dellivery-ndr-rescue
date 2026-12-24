"""Tests for the CUSTOMER_NOT_REACHABLE English NDR agent using FakeTMSServer and FakeLLM."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest

from fastapi.testclient import TestClient

from dellivery_tms import TMSClient
from dellivery_tms.storage import PostgresIdempotencyStore
from ndr_agent.app import create_app
from ndr_agent.engine import (
    STATE_CONFIRMED,
    STATE_NEEDS_OPS,
    STATE_OPTED_OUT,
    ConversationEngine,
    OptedOutCustomerError,
)
from ndr_agent.llm import ExtractionResult, LLMExtractionError
from ndr_agent.storage import PostgresAgentStore, SQLiteAgentStore

from tests.fake_tms import FakeTMSServer, FaultRule

# Wednesday 2026-12-23 13:30 IST (08:00 UTC)
# +1 = Thu 2026-12-24, +2 = Fri 2026-12-25, +3 = Sat 2026-12-26, +4 = Sun 2026-12-27
FIXED_NOW_UTC = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)


class FakeLLM:
    """Deterministic fake LLM recording all prompts it receives."""

    def __init__(self, handler=None) -> None:
        self.calls: list[dict] = []
        self._handler = handler

    def extract(
        self,
        masked_text: str,
        *,
        state: str,
        proposed_date: str | None = None,
        proposed_slot: str | None = None,
    ) -> ExtractionResult:
        self.calls.append(
            {
                "masked_text": masked_text,
                "state": state,
                "proposed_date": proposed_date,
                "proposed_slot": proposed_slot,
            }
        )
        if self._handler is not None:
            return self._handler(masked_text, state, proposed_date, proposed_slot)

        low = masked_text.lower()
        if "yes but friday" in low:
            return ExtractionResult(
                intent="change_or_condition",
                weekday="friday",
                has_condition=True,
            )
        if low.strip() in {"yes", "yes please", "ok yes", "confirm"}:
            return ExtractionResult(intent="confirm_yes")
        if "tomorrow" in low and "evening" in low:
            return ExtractionResult(intent="provide_slot", day_offset=1, slot="evening")
        if "tomorrow" in low and "morning" in low:
            return ExtractionResult(intent="provide_slot", day_offset=1, slot="morning")
        if "sunday" in low:
            return ExtractionResult(intent="provide_slot", weekday="sunday", slot="morning")
        if "friday" in low:
            return ExtractionResult(intent="provide_slot", weekday="friday", slot="afternoon")
        return ExtractionResult(intent="question")


class NDRAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "agent_test.db"
        self.tms_server = FakeTMSServer()
        self.tms_server.start()
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR001",
                "awb": "AWB_EN_1",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 2,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {
                    "name": "Priya Pillai",
                    "phone": "9876543210",
                    "preferred_language": "en",
                },
                "address": {
                    "line1": "316, Station Road",
                    "landmark": "Metro Gate 2",
                    "city": "Pune",
                    "pincode": "411001",
                },
            }
        ]
        self.tms_client = TMSClient(
            self.tms_server.base_url,
            db_path=self.db_path,
            max_retries=1,
            backoff_base=0.01,
            backoff_jitter=0.0,
            timeout=0.3,
            wall_clock_fn=lambda: FIXED_NOW_UTC,
        )
        self.store = SQLiteAgentStore(self.db_path)

    def tearDown(self) -> None:
        self.tms_client.close()
        self.store.close()
        self.tms_server.stop()
        self.tmpdir.cleanup()

    def _reattempt_requests(self, awb: str = "AWB_EN_1"):
        return [r for r in self.tms_server.requests if r.method == "POST" and r.path == f"/v1/shipments/{awb}/reattempt"]

    def test_happy_path_yes_but_friday_and_repeated_yes(self) -> None:
        llm = FakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )

        start = engine.start_conversation(awb="AWB_EN_1", tms_api_key="test-key-1")
        cid = start["conversation_id"]
        self.assertIn("AWB_EN_1", start["messages"][0]["text"])

        # Step 1: customer proposes tomorrow evening (2026-12-24, evening)
        r1 = engine.handle_message(conversation_id=cid, text="Deliver tomorrow evening please")
        self.assertIn("Thu, 24 Dec", r1["messages"][0]["text"])
        self.assertIn("evening", r1["messages"][0]["text"])
        self.assertNotIn("booked", r1["messages"][0]["text"].lower())
        self.assertEqual(len(self._reattempt_requests()), 0)

        # Step 2: "Yes but Friday" -> NOT a clear yes; updates date to 2026-12-25 and asks again
        r2 = engine.handle_message(conversation_id=cid, text="Yes but Friday")
        self.assertIn("Fri, 25 Dec", r2["messages"][0]["text"])
        self.assertIn("confirm", r2["messages"][0]["text"].lower())
        self.assertNotIn("booked", r2["messages"][0]["text"].lower())
        self.assertEqual(len(self._reattempt_requests()), 0)

        # Step 3: clear "yes" -> writes to TMS with attempt_no=2 from NDR event -> says booked
        r3 = engine.handle_message(conversation_id=cid, text="Yes")
        self.assertIn("booked", r3["messages"][0]["text"].lower())
        self.assertIn("Fri, 25 Dec", r3["messages"][0]["text"])
        self.assertEqual(len(self._reattempt_requests()), 1)

        # Verify Idempotency-Key saved in SQLite and attempt_no=2 used
        conv = self.store.get_conversation(cid)
        self.assertEqual(conv.state, STATE_CONFIRMED)
        self.assertEqual(conv.attempt_no, 2)
        self.assertIsNotNone(conv.idempotency_key)

        # Step 4: Repeated "yes" on already-resolved conversation -> NO duplicate TMS write
        r4 = engine.handle_message(conversation_id=cid, text="Yes")
        self.assertIn("already booked", r4["messages"][0]["text"].lower())
        self.assertEqual(len(self._reattempt_requests()), 1)

        # Verify shipment timeline recorded
        timeline = self.store.get_shipment_timeline("AWB_EN_1")
        event_types = [e.event_type for e in timeline]
        self.assertIn("conversation_started", event_types)
        self.assertIn("confirmation_requested", event_types)
        self.assertIn("tms_reattempt_confirmed", event_types)

    def test_sunday_rejected_and_llm_failure_writes_nothing(self) -> None:
        def flaky_llm(masked_text, state, proposed_date, proposed_slot):
            if "fail" in masked_text:
                raise LLMExtractionError("simulated timeout")
            return ExtractionResult(intent="provide_slot", weekday="sunday", slot="morning")

        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=FakeLLM(flaky_llm),
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid = engine.start_conversation(awb="AWB_EN_1", tms_api_key="test-key-2")["conversation_id"]

        r_sun = engine.handle_message(conversation_id=cid, text="Sunday morning")
        self.assertIn("sunday", r_sun["messages"][0]["text"].lower())
        self.assertEqual(len(self._reattempt_requests()), 0)

        r_fail = engine.handle_message(conversation_id=cid, text="fail now")
        self.assertIn("couldn't process", r_fail["messages"][0]["text"].lower())
        self.assertEqual(len(self._reattempt_requests()), 0)

    def test_stop_checked_before_llm_and_blocks_future_conversations(self) -> None:
        llm = FakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid = engine.start_conversation(awb="AWB_EN_1", tms_api_key="test-key-3")["conversation_id"]

        reply = engine.handle_message(conversation_id=cid, text="STOP")
        self.assertIn("opted out", reply["messages"][0]["text"].lower())
        # LLM was never called for STOP
        self.assertEqual(len(llm.calls), 0)
        # TMS opt-out was called
        opt_outs = [r for r in self.tms_server.requests if r.path == "/v1/shipments/AWB_EN_1/opt-out"]
        self.assertEqual(len(opt_outs), 1)
        self.assertEqual(self.store.get_conversation(cid).state, STATE_OPTED_OUT)

        # Starting a new conversation with the same customer phone must be blocked
        with self.assertRaises(OptedOutCustomerError):
            engine.start_conversation(awb="AWB_EN_1", tms_api_key="test-key-3")

    def test_pii_masked_before_llm_and_logs(self) -> None:
        llm = FakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid = engine.start_conversation(awb="AWB_EN_1", tms_api_key="secret-tms-key-999")["conversation_id"]

        with self.assertLogs("ndr_agent.engine", level=logging.INFO) as log_ctx:
            engine.handle_message(
                conversation_id=cid,
                text="I am Priya Pillai, phone 9876543210. Deliver tomorrow morning.",
            )

        prompt_text = llm.calls[0]["masked_text"]
        self.assertNotIn("Priya Pillai", prompt_text)
        self.assertNotIn("9876543210", prompt_text)
        self.assertIn("[NAME]", prompt_text)
        self.assertIn("[PHONE]", prompt_text)

        joined_logs = "\n".join(log_ctx.output)
        self.assertNotIn("Priya Pillai", joined_logs)
        self.assertNotIn("9876543210", joined_logs)
        self.assertNotIn("secret-tms-key-999", joined_logs)

    def test_lost_write_response_checks_timeline_and_causes_single_reschedule(self) -> None:
        # Scenario A: 1st & 2nd attempts drop response after commit, so TMSClient raises UNKNOWN;
        # then engine checks shipment timeline -> sees reattempt landed -> confirms booked with 1 reschedule!
        llm = FakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid = engine.start_conversation(awb="AWB_EN_1", tms_api_key="test-key-4")["conversation_id"]
        engine.handle_message(conversation_id=cid, text="Deliver tomorrow morning")

        # max_retries=1 -> 2 attempts total; both drop_after_commit
        self.tms_server.faults[("POST", "/v1/shipments/AWB_EN_1/reattempt")].extend(
            [FaultRule(kind="drop_after_commit"), FaultRule(kind="drop_after_commit")]
        )
        res = engine.handle_message(conversation_id=cid, text="Yes")
        self.assertIn("booked", res["messages"][0]["text"].lower())
        self.assertEqual(self.store.get_conversation(cid).state, STATE_CONFIRMED)
        self.assertEqual(self.tms_server.reattempt_count("AWB_EN_1"), 1)
        self.assertEqual(len(self.tms_server.shipments["AWB_EN_1"]["timeline"]), 2)

    def test_lost_write_still_unknown_flags_for_ops_and_never_says_booked(self) -> None:
        # Scenario B: write fails with 503 on all attempts AND timeline check fails -> flagged for ops, never says booked
        llm = FakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid = engine.start_conversation(awb="AWB_EN_1", tms_api_key="test-key-5")["conversation_id"]
        engine.handle_message(conversation_id=cid, text="Deliver tomorrow morning")

        self.tms_server.faults[("POST", "/v1/shipments/AWB_EN_1/reattempt")].extend(
            [FaultRule(kind="status", status=503)] * 5
        )
        self.tms_server.faults[("GET", "/v1/shipments/AWB_EN_1")].extend(
            [FaultRule(kind="status", status=503)] * 3
        )

        res = engine.handle_message(conversation_id=cid, text="Yes")
        reply_lower = res["messages"][0]["text"].lower()
        self.assertNotIn("booked", reply_lower)
        self.assertIn("isn't confirmed yet", reply_lower)
        self.assertIn("ops team", reply_lower)

        conv = self.store.get_conversation(cid)
        self.assertEqual(conv.state, STATE_NEEDS_OPS)
        self.assertTrue(conv.needs_ops)
        self.assertIn("flagged_for_ops", [e.event_type for e in self.store.get_shipment_timeline("AWB_EN_1")])

    def test_eval_endpoints_gating_and_in_memory_key(self) -> None:
        llm = FakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )

        disabled_app = create_app(engine=engine, store=self.store, eval_hooks_enabled=False)
        with TestClient(disabled_app) as client:
            resp = client.post("/api/eval/conversations", json={"awb": "AWB_EN_1", "tms_api_key": "k"})
            self.assertEqual(resp.status_code, 404)

        enabled_app = create_app(engine=engine, store=self.store, eval_hooks_enabled=True)
        with TestClient(enabled_app) as client:
            r_start = client.post(
                "/api/eval/conversations",
                json={"awb": "AWB_EN_1", "tms_api_key": "in-memory-secret-xyz"},
            )
            self.assertEqual(r_start.status_code, 200)
            data = r_start.json()
            cid = data["conversation_id"]
            self.assertTrue(len(data["messages"]) >= 1)

            r_msg1 = client.post(
                f"/api/eval/conversations/{cid}/messages",
                json={"text": "Tomorrow evening please"},
            )
            self.assertEqual(r_msg1.status_code, 200)
            self.assertIn("Thu, 24 Dec", r_msg1.json()["messages"][0]["text"])

            r_msg2 = client.post(
                f"/api/eval/conversations/{cid}/messages",
                json={"text": "Yes"},
            )
            self.assertEqual(r_msg2.status_code, 200)
            self.assertIn("booked", r_msg2.json()["messages"][0]["text"].lower())

        # Verify raw TMS key is never persisted in SQLite
        raw_bytes = self.db_path.read_bytes()
        self.assertNotIn(b"in-memory-secret-xyz", raw_bytes)

    def test_postgres_stores_work_with_fake_dbapi(self) -> None:
        # Lightweight SQLite-backed adapter translating %s -> ? and SERIAL/BOOLEAN/ON CONFLICT
        # to verify PostgresIdempotencyStore & PostgresAgentStore query logic offline.
        class FakePgCursor:
            def __init__(self, conn):
                self._conn = conn
                self._rows = []
                self._idx = 0

            def execute(self, sql, params=()):
                if "ADD COLUMN IF NOT EXISTS" in sql or sql.strip().upper().startswith("SET LOCAL LOCK_TIMEOUT"):
                    return
                s = sql.replace("%s", "?").replace("FOR UPDATE", "")
                s = s.replace("SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
                s = s.replace("BOOLEAN NOT NULL DEFAULT FALSE", "INTEGER NOT NULL DEFAULT 0")
                if "RETURNING *" in s:
                    s = s.replace("RETURNING *", "")
                    cur = self._conn.execute(s, params)
                    self._rows = [dict(self._conn.execute("SELECT * FROM shipment_events WHERE id = ?", (cur.lastrowid,)).fetchone())]
                    return
                cur = self._conn.execute(s, params)
                self._rows = [dict(r) for r in cur.fetchall()] if cur.description else []

            def fetchone(self):
                return self._rows[0] if self._rows else None

            def fetchall(self):
                return list(self._rows)

        class FakePgConn:
            def __init__(self):
                self._conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._conn.row_factory = sqlite3.Row

            def cursor(self):
                return FakePgCursor(self._conn)

            def commit(self):
                self._conn.commit()

            def rollback(self):
                self._conn.rollback()

            def close(self):
                self._conn.close()

        pg_idem = PostgresIdempotencyStore("postgresql://fake/db", connect_fn=lambda _: FakePgConn())
        rec = pg_idem.acquire_or_create_write(
            tenant_key="sha256:t",
            awb="AWB_PG",
            attempt_no=1,
            action_type="reattempt",
            endpoint="/v1/shipments/AWB_PG/reattempt",
            body={"date": "2026-12-24", "slot": "morning", "note": ""},
        )
        self.assertEqual(rec.awb, "AWB_PG")
        pg_idem.close()

        pg_agent = PostgresAgentStore("postgresql://fake/db", connect_fn=lambda _: FakePgConn())
        pg_agent.mark_phone_opted_out("sha256:phone1", awb="AWB_PG")
        self.assertTrue(pg_agent.is_phone_opted_out("sha256:phone1"))
        ev = pg_agent.add_shipment_event("AWB_PG", "conversation_started", {"attempt_no": 1})
        self.assertEqual(ev.event_type, "conversation_started")
        pg_agent.close()


    def test_ops_timeline_requires_ops_password_and_eval_endpoints_unchanged(self) -> None:
        llm = FakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )

        # When OPS_PASSWORD is unset, timeline fails closed with 503
        unconfigured_app = create_app(
            engine=engine,
            store=self.store,
            eval_hooks_enabled=True,
            ops_password="",
        )
        with TestClient(unconfigured_app) as client:
            r = client.get("/api/shipments/AWB_EN_1/timeline")
            self.assertEqual(r.status_code, 503)

        # When OPS_PASSWORD is set, timeline requires auth; eval endpoints remain unchanged
        protected_app = create_app(
            engine=engine,
            store=self.store,
            eval_hooks_enabled=True,
            ops_password="ops-secret-pass",
        )
        with TestClient(protected_app) as client:
            # Eval endpoint works without OPS_PASSWORD
            r_eval = client.post(
                "/api/eval/conversations",
                json={"awb": "AWB_EN_1", "tms_api_key": "k-ops-test"},
            )
            self.assertEqual(r_eval.status_code, 200)

            # Timeline without auth -> 401
            self.assertEqual(client.get("/api/shipments/AWB_EN_1/timeline").status_code, 401)
            # Timeline with wrong password -> 401
            self.assertEqual(
                client.get("/api/shipments/AWB_EN_1/timeline", auth=("ops", "wrong")).status_code,
                401,
            )
            # Timeline with HTTP Basic password -> 200
            r_ok_basic = client.get("/api/shipments/AWB_EN_1/timeline", auth=("ops", "ops-secret-pass"))
            self.assertEqual(r_ok_basic.status_code, 200)
            self.assertEqual(r_ok_basic.json()["awb"], "AWB_EN_1")
            self.assertGreaterEqual(len(r_ok_basic.json()["events"]), 1)

            # Timeline with X-Ops-Password header -> 200
            r_ok_hdr = client.get(
                "/api/shipments/AWB_EN_1/timeline",
                headers={"X-Ops-Password": "ops-secret-pass"},
            )
            self.assertEqual(r_ok_hdr.status_code, 200)

    def test_slot_abbreviations_evng_eve_mrng_aftn_and_localized_display_dates(self) -> None:
        from ndr_agent.dates import format_display_date
        from ndr_agent.llm import LLMExtractionError

        # Localized date formatting
        self.assertEqual(format_display_date("2026-12-24", "en"), "Thu, 24 Dec")
        self.assertEqual(format_display_date("2026-12-24", "hinglish"), "Thu, 24 Dec")
        self.assertEqual(format_display_date("2026-12-24", "hi"), "गुरु, 24 दिस")
        self.assertEqual(format_display_date("2026-12-24", "ta"), "வியாழன், 24 டிச")

        class _FailingLLM:
            def extract(self, masked_text: str, *, state: str, proposed_date=None, proposed_slot=None):
                raise LLMExtractionError("simulated down")

        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=_FailingLLM(),
            now_fn=lambda: FIXED_NOW_UTC,
        )
        for text, expected_slot in [
            ("Evng", "evening"),
            ("eve", "evening"),
            ("mrng", "morning"),
            ("aftn", "afternoon"),
        ]:
            start = engine.start_conversation(awb="AWB_EN_1", tms_api_key="k-abbr")
            cid = start["conversation_id"]
            r1 = engine.handle_message(conversation_id=cid, text=text)
            reply = r1["messages"][0]["text"]
            self.assertIn(expected_slot, reply)
            self.assertNotIn("couldn't process", reply.lower())

        # Negated abbreviation must NOT guess a slot
        start_neg = engine.start_conversation(awb="AWB_EN_1", tms_api_key="k-abbr-neg")
        r_neg = engine.handle_message(conversation_id=start_neg["conversation_id"], text="not evng")
        self.assertIn("couldn't process", r_neg["messages"][0]["text"].lower())

        # Also works when LLM succeeds but returns slot=None
        class _NullSlotLLM:
            def extract(self, masked_text: str, *, state: str, proposed_date=None, proposed_slot=None):
                return ExtractionResult(intent="provide_slot", day_offset=1, slot=None)

        engine2 = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=_NullSlotLLM(),
            now_fn=lambda: FIXED_NOW_UTC,
        )
        s2 = engine2.start_conversation(awb="AWB_EN_1", tms_api_key="k-abbr2")
        r2 = engine2.handle_message(conversation_id=s2["conversation_id"], text="tomorrow evng")
        self.assertIn("Thu, 24 Dec", r2["messages"][0]["text"])
        self.assertIn("evening", r2["messages"][0]["text"])

    def test_llm_fallback_model_only_on_429_5xx_or_timeout(self) -> None:
        import json as _json
        import httpx
        from ndr_agent.llm import GeminiExtractor, LLMExtractionError

        def _ok_resp(intent: str = "provide_slot", slot: str = "evening") -> httpx.Response:
            body = {
                "candidates": [
                    {"content": {"parts": [{"text": _json.dumps({"intent": intent, "day_offset": 1, "slot": slot})}]}}
                ]
            }
            return httpx.Response(200, json=body)

        for trigger in ("429", "503", "timeout"):
            calls: list[str] = []

            def handler(request: httpx.Request, _t: str = trigger, _calls: list[str] = calls) -> httpx.Response:
                _calls.append(request.url.path)
                if "primary-m" in request.url.path:
                    if _t == "429":
                        return httpx.Response(429, json={"error": "rate"})
                    if _t == "503":
                        return httpx.Response(503, json={"error": "down"})
                    raise httpx.ReadTimeout("timed out")
                return _ok_resp()

            ext = GeminiExtractor(
                api_key="test-key",
                model="primary-m",
                fallback_model="fallback-m",
                max_retries=0,
                transport=httpx.MockTransport(handler),
            )
            res = ext.extract("tomorrow [PHONE_1]", state="AWAITING_SLOT")
            self.assertEqual(res.intent, "provide_slot")
            self.assertEqual(res.day_offset, 1)
            self.assertEqual(res.slot, "evening")
            self.assertEqual(len(calls), 2)
            self.assertIn("primary-m", calls[0])
            self.assertIn("fallback-m", calls[1])

        # Non-429 4xx (e.g. 400) and invalid JSON must NOT trigger fallback_model
        for bad_mode in ("400", "bad_json"):
            calls_no_fb: list[str] = []

            def handler_no_fb(request: httpx.Request, _m: str = bad_mode, _c: list[str] = calls_no_fb) -> httpx.Response:
                _c.append(request.url.path)
                if _m == "400":
                    return httpx.Response(400, json={"error": "bad request"})
                return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "not-json"}]}}]})

            ext_no_fb = GeminiExtractor(
                api_key="test-key",
                model="primary-m",
                fallback_model="fallback-m",
                max_retries=0,
                transport=httpx.MockTransport(handler_no_fb),
            )
            with self.assertRaises(LLMExtractionError):
                ext_no_fb.extract("hello", state="AWAITING_SLOT")
            self.assertEqual(len(calls_no_fb), 1)
            self.assertIn("primary-m", calls_no_fb[0])
