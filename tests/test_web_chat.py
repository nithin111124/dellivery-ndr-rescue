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
