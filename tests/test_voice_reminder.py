"""Tests for Telnyx outbound voice reminders, webhook verification, deduplication, and ops trigger."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import json
import os
import tempfile
import time
import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient
import httpx

from dellivery_tms.client import TMSClient
from ndr_agent.app import create_app
from ndr_agent.engine import ConversationEngine, STATE_CONFIRMED
from ndr_agent.llm import ExtractionResult
from ndr_agent.outreach import OutreachWorker
from ndr_agent.storage import SQLiteAgentStore
from ndr_agent.voice import TelnyxVoiceClient, get_voice_script_and_config, is_voice_enabled
from tests.fake_tms import FakeTMSServer


FIXED_NOW_UTC = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)


class _DummyLLM:
    def extract(self, masked_text: str, *, state: str, proposed_date=None, proposed_slot=None) -> ExtractionResult:
        return ExtractionResult(intent="question")


def _sign_webhook(priv_key: Ed25519PrivateKey, raw_body: bytes, ts: int | None = None) -> dict[str, str]:
    stamp = str(ts if ts is not None else int(time.time()))
    sig = priv_key.sign(f"{stamp}|".encode("utf-8") + raw_body)
    return {
        "telnyx-signature-ed25519": base64.b64encode(sig).decode("ascii"),
        "telnyx-timestamp": stamp,
        "Content-Type": "application/json",
    }


class VoiceReminderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "voice_test.db")
        self.tms_server = FakeTMSServer()
        self.tms_server.start()
        self.clock = [FIXED_NOW_UTC]
        self.tms_client = TMSClient(
            base_url=self.tms_server.base_url,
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
        self.store.close()
        self.tms_client.close()
        self.tms_server.stop()
        self._tmpdir.cleanup()

    def test_voice_disabled_by_default_and_scripts_never_include_pii_or_links(self) -> None:
        prev = os.environ.pop("VOICE_ENABLED", None)
        try:
            self.assertFalse(is_voice_enabled())
        finally:
            if prev is not None:
                os.environ["VOICE_ENABLED"] = prev

        for lang in ("en", "hinglish", "hi", "ta"):
            script, voice_id, tts_lang = get_voice_script_and_config(lang)
            self.assertTrue(voice_id)
            self.assertTrue(tts_lang)
            self.assertNotIn("http", script.lower())
            self.assertNotIn("/c/", script.lower())
            if lang in ("en", "hinglish"):
                self.assertIn("Dellivery", script)

    def test_outreach_calls_only_voice_test_number_once_and_ops_handoff_still_fires_on_failure(self) -> None:
        telnyx_calls: list[dict] = []
        fail_calls = [False]

        def telnyx_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            telnyx_calls.append({"path": request.url.path, "body": body})
            if fail_calls[0]:
                return httpx.Response(500, json={"errors": [{"detail": "down"}]})
            return httpx.Response(200, json={"data": {"call_control_id": f"cc_{len(telnyx_calls)}"}})

        vc = TelnyxVoiceClient(
            api_key="telnyx-test-key",
            connection_id="conn-123",
            from_number="+15550001111",
            test_number="+919999988888",
            transport=httpx.MockTransport(telnyx_handler),
        )
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_V1",
                "awb": "AWB_V1",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "attempted_at": self.clock[0].isoformat(),
                "customer": {"name": "Asha", "phone": "9811122233", "preferred_language": "hi"},
                "address": {"line1": "12 MG Road", "city": "Mumbai", "pincode": "400001"},
            }
        ]
        worker = OutreachWorker(
            tms_client=self.tms_client,
            store=self.store,
            api_key_fn=lambda: "tms-key",
            now_fn=lambda: self.clock[0],
            reminder_wait_seconds=100,
            voice_wait_seconds=50,
            ops_handoff_wait_seconds=200,
            voice_client=vc,
            voice_enabled=True,
        )

        # T=0: start chat
        s1 = worker.run_once()
        self.assertEqual(s1["started"], 1)
        self.assertEqual(len(telnyx_calls), 0)

        # T=100s: chat reminder sent
        self.clock[0] += timedelta(seconds=100)
        s2 = worker.run_once()
        self.assertEqual(s2["reminded"], 1)
        self.assertEqual(len(telnyx_calls), 0)

        # T=160s (60s after reminder >= 50s voice_wait, < 200s ops_handoff): place ONE failing call
        fail_calls[0] = True
        self.clock[0] += timedelta(seconds=60)
        s3 = worker.run_once()
        self.assertEqual(s3["voice_called"], 0)
        self.assertEqual(len(telnyx_calls), 1)
        # Must dial ONLY VOICE_TEST_NUMBER, never dataset phone 9811122233
        self.assertEqual(telnyx_calls[0]["body"]["to"], "+919999988888")

        # T=180s: must NOT call a second time for the same (awb, attempt_no)
        fail_calls[0] = False
        self.clock[0] += timedelta(seconds=20)
        worker.run_once()
        self.assertEqual(len(telnyx_calls), 1)

        # T=300s (200s after reminder): ops handoff still happens on time despite call failure!
        self.clock[0] += timedelta(seconds=120)
        s4 = worker.run_once()
        self.assertEqual(s4["ops_flagged"], 1)
        tl = self.store.get_shipment_timeline("AWB_V1")
        ev_types = [e.event_type for e in tl]
        self.assertIn("voice_call_failed", ev_types)
        self.assertIn("flagged_for_ops", ev_types)
        for e in tl:
            raw = json.dumps(e.details)
            self.assertNotIn("9811122233", raw)
            self.assertNotIn("9999988888", raw)
        vc.close()

    def test_telnyx_webhook_signature_dedup_and_ops_voice_trigger(self) -> None:
        priv = Ed25519PrivateKey.generate()
        pub_b64 = base64.b64encode(priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode("ascii")

        telnyx_reqs: list[dict] = []

        def telnyx_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            telnyx_reqs.append({"path": request.url.path, "body": body})
            if request.url.path == "/v2/calls":
                return httpx.Response(200, json={"data": {"call_control_id": "cc-demo-1"}})
            return httpx.Response(200, json={"data": {"result": "ok"}})

        vc = TelnyxVoiceClient(
            api_key="telnyx-key",
            connection_id="conn-1",
            from_number="+15550001111",
            test_number="+919999988888",
            transport=httpx.MockTransport(telnyx_handler),
        )
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=_DummyLLM(),
            now_fn=lambda: self.clock[0],
        )
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_DEMO",
                "awb": "AWB_DEMO",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "Raj", "phone": "9822211100", "preferred_language": "ta"},
                "address": {"line1": "5 Anna Salai", "city": "Chennai", "pincode": "600001"},
            }
        ]
        cid = engine.start_conversation(awb="AWB_DEMO", tms_api_key="k-demo")["conversation_id"]

        app = create_app(
            engine=engine,
            store=self.store,
            ops_password="ops-pw",
            voice_client=vc,
            voice_enabled=True,
            telnyx_public_key=pub_b64,
        )
        with TestClient(app) as client:
            # Ops route requires password
            self.assertEqual(client.post("/api/ops/shipments/AWB_DEMO/voice-call").status_code, 401)

            # Ops triggers 1 demo call -> succeeds, dials ONLY VOICE_TEST_NUMBER
            r_call = client.post("/api/ops/shipments/AWB_DEMO/voice-call", headers={"X-Ops-Password": "ops-pw"})
            self.assertEqual(r_call.status_code, 200)
            self.assertEqual(telnyx_reqs[0]["body"]["to"], "+919999988888")
            client_state = telnyx_reqs[0]["body"]["client_state"]

            # Second demo call for same AWB+attempt -> blocked (409)
            r_call2 = client.post("/api/ops/shipments/AWB_DEMO/voice-call", headers={"X-Ops-Password": "ops-pw"})
            self.assertEqual(r_call2.status_code, 409)

            # Invalid webhook signature -> 403
            answered_payload = json.dumps(
                {
                    "data": {
                        "id": "evt-1",
                        "event_type": "call.answered",
                        "payload": {"call_control_id": "cc-demo-1", "client_state": client_state},
                    }
                }
            ).encode("utf-8")
            self.assertEqual(client.post("/telnyx/webhook", content=answered_payload).status_code, 403)

            # Valid webhook call.answered -> speaks Tamil reminder once
            hdrs1 = _sign_webhook(priv, answered_payload)
            r_w1 = client.post("/telnyx/webhook", content=answered_payload, headers=hdrs1)
            self.assertEqual(r_w1.status_code, 200)
            self.assertEqual(r_w1.json()["status"], "ok")
            speak_reqs = [r for r in telnyx_reqs if r["path"].endswith("/actions/speak")]
            self.assertEqual(len(speak_reqs), 1)
            self.assertEqual(speak_reqs[0]["body"]["voice"], "Azure.ta-IN-PallaviNeural")

            # Repeated call.answered (even with new event id) -> duplicate_ignored, no second speak/log
            answered_dup = json.dumps(
                {
                    "data": {
                        "id": "evt-1-retry",
                        "event_type": "call.answered",
                        "payload": {"call_control_id": "cc-demo-1", "client_state": client_state},
                    }
                }
            ).encode("utf-8")
            r_w2 = client.post("/telnyx/webhook", content=answered_dup, headers=_sign_webhook(priv, answered_dup))
            self.assertEqual(r_w2.status_code, 200)
            self.assertEqual(r_w2.json()["status"], "duplicate_ignored")
            self.assertEqual(len([r for r in telnyx_reqs if r["path"].endswith("/actions/speak")]), 1)

            # call.speak.ended -> hangs up
            ended_payload = json.dumps(
                {
                    "data": {
                        "id": "evt-2",
                        "event_type": "call.speak.ended",
                        "payload": {"call_control_id": "cc-demo-1", "client_state": client_state},
                    }
                }
            ).encode("utf-8")
            r_w3 = client.post("/telnyx/webhook", content=ended_payload, headers=_sign_webhook(priv, ended_payload))
            self.assertEqual(r_w3.status_code, 200)
            self.assertEqual(len([r for r in telnyx_reqs if r["path"].endswith("/actions/hangup")]), 1)

            # Skip rule check: resolved conversation cannot be voice-called
            self.store.update_conversation(cid, state=STATE_CONFIRMED)
            self.tms_server.ndr_items[0]["attempt_no"] = 2
            cid2 = engine.start_conversation(awb="AWB_DEMO", tms_api_key="k-demo")["conversation_id"]
            self.store.update_conversation(cid2, human_takeover=True)
            r_take = client.post("/api/ops/shipments/AWB_DEMO/voice-call", headers={"X-Ops-Password": "ops-pw"})
            self.assertEqual(r_take.status_code, 409)
        vc.close()

    def test_upgrades_from_main_schema_without_voice_called_at_or_webhook_table(self) -> None:
        import sqlite3

        upgrade_db = os.path.join(self._tmpdir.name, "main_schema.db")
        conn = sqlite3.connect(upgrade_db)
        conn.executescript(
            """
            CREATE TABLE opted_out_phones (
                phone_hash TEXT PRIMARY KEY, awb TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE conversations (
                conversation_id TEXT PRIMARY KEY, awb TEXT NOT NULL, attempt_no INTEGER NOT NULL,
                phone_hash TEXT NOT NULL, state TEXT NOT NULL, language TEXT NOT NULL DEFAULT 'en',
                reason_code TEXT NOT NULL DEFAULT 'CUSTOMER_NOT_REACHABLE', pending_action TEXT,
                proposed_date TEXT, proposed_slot TEXT, proposed_line1 TEXT, proposed_landmark TEXT,
                proposed_city TEXT, proposed_pincode TEXT, proposed_rto_reason TEXT,
                ndr_city TEXT, ndr_pincode TEXT, ndr_attempted_at TEXT, idempotency_key TEXT,
                action_fingerprint TEXT, needs_ops INTEGER NOT NULL DEFAULT 0,
                human_takeover INTEGER NOT NULL DEFAULT 0, last_customer_reply_at TEXT,
                chat_token TEXT, started_by TEXT NOT NULL DEFAULT 'outreach',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE outreach_jobs (
                awb TEXT NOT NULL, attempt_no INTEGER NOT NULL, conversation_id TEXT,
                phone_hash TEXT NOT NULL, status TEXT NOT NULL, initial_sent_at TEXT NOT NULL,
                reminder_sent_at TEXT, ops_flagged_at TEXT, PRIMARY KEY (awb, attempt_no)
            );
            CREATE TABLE conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
                role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE shipment_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, awb TEXT NOT NULL, conversation_id TEXT,
                event_type TEXT NOT NULL, details_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            INSERT INTO conversations (
                conversation_id, awb, attempt_no, phone_hash, state, created_at, updated_at
            ) VALUES ('cid-main-1', 'AWB_MAIN_1', 1, 'h1', 'AWAITING_SLOT', '2026-12-23T08:00:00Z', '2026-12-23T08:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO outreach_jobs (
                awb, attempt_no, conversation_id, phone_hash, status, initial_sent_at, reminder_sent_at, ops_flagged_at
            ) VALUES ('AWB_MAIN_1', 1, 'cid-main-1', 'h1', 'REMINDED', '2026-12-23T08:00:00Z', '2026-12-23T10:00:00Z', NULL)
            """
        )
        conn.commit()
        conn.close()

        upgraded = SQLiteAgentStore(upgrade_db)
        try:
            jobs = upgraded.list_active_outreach_jobs()
            self.assertEqual(len(jobs), 1)
            self.assertIsNone(jobs[0][0].voice_called_at)
            self.assertTrue(
                upgraded.claim_voice_call(
                    awb="AWB_MAIN_1",
                    attempt_no=1,
                    conversation_id="cid-main-1",
                    phone_hash="h1",
                    now_iso="2026-12-23T11:00:00Z",
                )
            )
            self.assertFalse(
                upgraded.claim_voice_call(
                    awb="AWB_MAIN_1",
                    attempt_no=1,
                    conversation_id="cid-main-1",
                    phone_hash="h1",
                    now_iso="2026-12-23T11:05:00Z",
                )
            )
            self.assertTrue(upgraded.claim_telnyx_webhook_event(event_id="e1", call_control_id="cc1", event_type="call.answered"))
            self.assertFalse(upgraded.claim_telnyx_webhook_event(event_id="e1", call_control_id="cc1", event_type="call.answered"))
        finally:
            upgraded.close()

    def test_health_head_and_webhook_rejection_logging_without_secrets(self) -> None:
        priv = Ed25519PrivateKey.generate()
        pub_b64 = base64.b64encode(priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode("ascii")
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=_DummyLLM(),
            now_fn=lambda: self.clock[0],
        )
        app = create_app(
            engine=engine,
            store=self.store,
            ops_password="ops-pw",
            telnyx_public_key=pub_b64,
        )
        payload = json.dumps({"data": {"id": "e1", "event_type": "call.answered", "payload": {}}}).encode("utf-8")

        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.head("/health").status_code, 200)

            with self.assertLogs("ndr_agent.app", level="WARNING") as cm:
                self.assertEqual(client.post("/telnyx/webhook", content=payload).status_code, 403)
                stale_hdrs = _sign_webhook(priv, payload, ts=int(time.time()) - 600)
                self.assertEqual(client.post("/telnyx/webhook", content=payload, headers=stale_hdrs).status_code, 403)
                bad_sig_hdrs = _sign_webhook(priv, b"other-body")
                self.assertEqual(client.post("/telnyx/webhook", content=payload, headers=bad_sig_hdrs).status_code, 403)

            joined = "\n".join(cm.output)
            self.assertIn("reason=missing header", joined)
            self.assertIn("reason=stale timestamp", joined)
            self.assertIn("reason=signature mismatch", joined)
            self.assertIn("decoded_key_len=32", joined)
            self.assertNotIn(pub_b64, joined)

        # Bad key format logs reason=bad key format and never leaks the key
        bad_key = "not-valid-base64!!!"
        app_bad = create_app(
            engine=engine,
            store=self.store,
            ops_password="ops-pw",
            telnyx_public_key=bad_key,
        )
        with TestClient(app_bad) as client_bad:
            with self.assertLogs("ndr_agent.app", level="WARNING") as cm2:
                hdrs = _sign_webhook(priv, payload)
                self.assertEqual(client_bad.post("/telnyx/webhook", content=payload, headers=hdrs).status_code, 403)
            joined2 = "\n".join(cm2.output)
            self.assertIn("reason=bad key format", joined2)
            self.assertNotIn(bad_key, joined2)
