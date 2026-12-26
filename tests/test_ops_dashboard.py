"""Tests for the password-protected Ops Dashboard, timeline metrics, token tracking, and cookie auth."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import tempfile
import unittest

from fastapi.testclient import TestClient
import httpx

from dellivery_tms.client import TMSClient
from ndr_agent.app import create_app
from ndr_agent.engine import ConversationEngine
from ndr_agent.llm import ExtractionResult, GeminiExtractor
from ndr_agent.storage import SQLiteAgentStore
from tests.fake_tms import FakeTMSServer


FIXED_NOW_UTC = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)


class _TokenFakeLLM:
    def extract(self, masked_text: str, *, state: str, proposed_date=None, proposed_slot=None) -> ExtractionResult:
        low = masked_text.lower()
        if "yes" in low:
            return ExtractionResult(intent="confirm_yes", prompt_tokens=100, completion_tokens=20, total_tokens=120, model_used="gemini-2.5-flash-lite")
        if "tomorrow" in low:
            return ExtractionResult(intent="provide_slot", day_offset=1, slot="evening", prompt_tokens=150, completion_tokens=30, total_tokens=180, model_used="gemini-2.5-flash-lite")
        return ExtractionResult(intent="question", prompt_tokens=50, completion_tokens=10, total_tokens=60, model_used="gemini-2.5-flash-lite")


class OpsDashboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "ops_test.db")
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

    def test_cookie_security_rate_limit_and_no_phone_or_tms_calls_on_load(self) -> None:
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=_TokenFakeLLM(),
            now_fn=lambda: FIXED_NOW_UTC,
        )
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_OPS_1",
                "awb": "AWB_OPS_1",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "attempted_at": (FIXED_NOW_UTC - timedelta(minutes=30)).isoformat(),
                "customer": {"name": "Asha", "phone": "9876543210", "preferred_language": "en"},
                "address": {"line1": "12 MG Road", "city": "Mumbai", "pincode": "400001"},
            }
        ]
        cid = engine.start_conversation(awb="AWB_OPS_1", tms_api_key="k-ops-1")["conversation_id"]
        self.store.update_conversation(cid, needs_ops=True)
        self.store.add_shipment_event("AWB_OPS_1", "flagged_for_ops", {"reason": "test"}, conversation_id=cid)

        app = create_app(engine=engine, store=self.store, ops_password="secret-ops-pass")
        with TestClient(app, base_url="https://testserver") as client:
            # Unauthenticated /ops -> 401 login page
            r_unauth = client.get("/ops")
            self.assertEqual(r_unauth.status_code, 401)
            self.assertIn("Ops Password", r_unauth.text)

            # 5 wrong password attempts -> 429 on 6th
            for _ in range(5):
                r_bad = client.post("/ops/login", data={"password": "wrong"}, headers={"X-Forwarded-For": "1.2.3.4"})
                self.assertEqual(r_bad.status_code, 401)
            r_lim = client.post("/ops/login", data={"password": "wrong"}, headers={"X-Forwarded-For": "1.2.3.4"})
            self.assertEqual(r_lim.status_code, 429)
            self.assertIn("Retry-After", r_lim.headers)

            # Valid login from another IP sets HttpOnly, Secure, SameSite=strict cookie with expiry
            r_ok = client.post(
                "/ops/login",
                data={"password": "secret-ops-pass"},
                headers={"X-Forwarded-For": "5.6.7.8"},
                follow_redirects=False,
            )
            self.assertEqual(r_ok.status_code, 303)
            set_cookie = r_ok.headers.get("set-cookie", "")
            self.assertIn("ops_session=", set_cookie)
            self.assertIn("HttpOnly", set_cookie)
            self.assertIn("Secure", set_cookie)
            self.assertIn("samesite=strict", set_cookie.lower())
            self.assertIn("Max-Age=28800", set_cookie)

            # Clear TMS request log before loading /ops to prove page loads never call TMS
            self.tms_server.requests.clear()
            r_dash = client.get("/ops", headers={"X-Forwarded-For": "5.6.7.8"})
            self.assertEqual(r_dash.status_code, 200)
            self.assertEqual(len(self.tms_server.requests), 0)
            self.assertIn("Needs attention", r_dash.text)
            self.assertIn("AWB_OPS_1", r_dash.text)
            self.assertIn("Not available from sandbox", r_dash.text)
            self.assertIn("Not enough data", r_dash.text)
            self.assertIn("Re-attempt Scheduled % of Contacted", r_dash.text)
            self.assertIn("Proxy only — not actual rescues", r_dash.text)
            self.assertIn("Updated (IST)", r_dash.text)
            self.assertIn("IST", r_dash.text)
            self.assertNotIn("9876543210", r_dash.text)

            # Takeover, reply, release via ops API using the same session cookie
            r_take = client.post(f"/api/ops/conversations/{cid}/takeover", headers={"X-Forwarded-For": "5.6.7.8"})
            self.assertEqual(r_take.status_code, 200)
            self.assertTrue(r_take.json()["human_takeover"])

            r_msg = client.post(
                f"/api/ops/conversations/{cid}/messages",
                json={"text": "Ops will call you shortly."},
                headers={"X-Forwarded-For": "5.6.7.8"},
            )
            self.assertEqual(r_msg.status_code, 200)

            r_rel = client.post(f"/api/ops/conversations/{cid}/release", headers={"X-Forwarded-For": "5.6.7.8"})
            self.assertEqual(r_rel.status_code, 200)
            self.assertFalse(r_rel.json()["human_takeover"])

    def test_metrics_from_timeline_attempted_at_and_gemini_token_tracking(self) -> None:
        # Verify GeminiExtractor records usageMetadata token counts
        def _handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": json.dumps({"intent": "provide_slot", "day_offset": 1, "slot": "evening"})}]}}],
                    "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 40, "totalTokenCount": 240},
                },
            )

        gem = GeminiExtractor(api_key="k", model="gemini-2.5-flash-lite", transport=httpx.MockTransport(_handler))
        ext = gem.extract("tomorrow evening", state="AWAITING_SLOT")
        self.assertEqual(ext.prompt_tokens, 200)
        self.assertEqual(ext.completion_tokens, 40)
        self.assertEqual(ext.total_tokens, 240)
        gem.close()

        # Now run 3 conversations: 1 resolved reattempt, 1 needs_ops, 1 abusive close
        clock = [FIXED_NOW_UTC]
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=_TokenFakeLLM(),
            now_fn=lambda: clock[0],
        )
        attempted_at_1 = (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat()
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_M1",
                "awb": "AWB_M1",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "attempted_at": attempted_at_1,
                "customer": {"name": "A", "phone": "9811111111", "preferred_language": "en"},
                "address": {"line1": "1 Road", "city": "Mumbai", "pincode": "400001"},
            },
            {
                "ndr_id": "NDR_M2",
                "awb": "AWB_M2",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 2,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "attempted_at": (FIXED_NOW_UTC - timedelta(minutes=10)).isoformat(),
                "customer": {"name": "B", "phone": "9822222222", "preferred_language": "en"},
                "address": {"line1": "2 Road", "city": "Mumbai", "pincode": "400001"},
            },
            {
                "ndr_id": "NDR_M3",
                "awb": "AWB_M3",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "attempted_at": (FIXED_NOW_UTC - timedelta(minutes=5)).isoformat(),
                "customer": {"name": "C", "phone": "9833333333", "preferred_language": "en"},
                "address": {"line1": "3 Road", "city": "Mumbai", "pincode": "400001"},
            },
        ]

        c1 = engine.start_conversation(awb="AWB_M1", tms_api_key="k-m1")["conversation_id"]
        engine.handle_message(conversation_id=c1, text="tomorrow evening")
        clock[0] = FIXED_NOW_UTC + timedelta(minutes=5)
        engine.handle_message(conversation_id=c1, text="yes")

        # Needs-ops case (not resolved)
        c2 = engine.start_conversation(awb="AWB_M2", tms_api_key="k-m2")["conversation_id"]
        self.store.update_conversation(c2, needs_ops=True)
        self.store.add_shipment_event("AWB_M2", "flagged_for_ops", {"reason": "manual"}, conversation_id=c2)

        # Abusive close (not resolved)
        c3 = engine.start_conversation(awb="AWB_M3", tms_api_key="k-m3")["conversation_id"]
        engine.handle_message(conversation_id=c3, text="you are an idiot")

        metrics = self.store.get_ops_metrics()
        self.assertEqual(metrics["contacted"], 3)
        self.assertEqual(metrics["resolved"], 1)
        self.assertEqual(metrics["reattempt_scheduled"], 1)
        self.assertEqual(metrics["reattempt_scheduled_pct"], 33.3)
        self.assertEqual(metrics["reattempt_scheduled_pct_label"], "33.3%")
        self.assertEqual(metrics["rescued_pct_label"], "Not available from sandbox")
        self.assertEqual(metrics["needs_ops"], 1)
        self.assertEqual(metrics["abusive_closed"], 1)
        self.assertEqual(metrics["rescued"], 0)
        self.assertEqual(metrics["delivery_status_label"], "Not available from sandbox")
        self.assertEqual(metrics["cost_per_rescue_label"], "Not enough data")
        # Resolve time started at attempted_at (now - 20m) and finished at now = 20m = 1200s
        self.assertAlmostEqual(metrics["median_resolve_seconds"], 1200.0, delta=10.0)
        # Recorded token count from c1 LLM call (180 tokens)
        self.assertEqual(metrics["total_tokens"], 180)
        self.assertIsNotNone(metrics["ai_cost_per_reattempt_inr_estimate"])

        # Needs attention filter returns c2 first
        needs_att = self.store.list_conversations(filter_mode="needs_attention")
        self.assertEqual([c.awb for c in needs_att], ["AWB_M2"])
        resolved_list = self.store.list_conversations(filter_mode="resolved")
        self.assertEqual([c.awb for c in resolved_list], ["AWB_M1"])
        abusive_list = self.store.list_conversations(filter_mode="abusive_closed")
        self.assertEqual([c.awb for c in abusive_list], ["AWB_M3"])

    def test_ops_live_polling_endpoint_and_ui_safety_without_tms_or_llm(self) -> None:
        class _FailIfCalledLLM:
            def extract(self, *args, **kwargs):
                raise AssertionError("LLM must not be called during ops polling")

        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=_FailIfCalledLLM(),
            now_fn=lambda: FIXED_NOW_UTC,
        )
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_LIVE_1",
                "awb": "AWB_LIVE_1",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "Asha", "phone": "9876500001", "preferred_language": "en"},
                "address": {"line1": "12 MG Road", "city": "Mumbai", "pincode": "400001"},
            }
        ]
        cid = engine.start_conversation(awb="AWB_LIVE_1", tms_api_key="k-live")["conversation_id"]
        self.store.update_conversation(cid, needs_ops=True)

        app = create_app(engine=engine, store=self.store, ops_password="secret-ops-pass")
        with TestClient(app, base_url="https://testserver") as client:
            # Unauthenticated poll -> 401
            self.assertEqual(client.get(f"/api/ops/conversations/{cid}/live").status_code, 401)

            # Sign in
            r_login = client.post("/ops/login", data={"password": "secret-ops-pass"}, follow_redirects=False)
            self.assertEqual(r_login.status_code, 303)

            # Dashboard page includes 3s polling, scroll check, textContent escaping, and session-expired prompt
            r_dash = client.get("/ops")
            self.assertEqual(r_dash.status_code, 200)
            self.assertIn("3000", r_dash.text)
            self.assertIn("isNearBottom", r_dash.text)
            self.assertIn("ops-session-expired", r_dash.text)
            self.assertIn("textContent", r_dash.text)

            # Simulate a new customer message arriving while ops has the conversation open
            self.store.add_message(cid, "customer", "Hello <script>alert(1)</script>")
            self.store.add_shipment_event("AWB_LIVE_1", "customer_message", {"state": "AWAITING_SLOT"}, conversation_id=cid)

            self.tms_server.requests.clear()
            r_live = client.get(f"/api/ops/conversations/{cid}/live")
            self.assertEqual(r_live.status_code, 200)
            self.assertEqual(len(self.tms_server.requests), 0)
            data = r_live.json()
            self.assertEqual(data["awb"], "AWB_LIVE_1")
            self.assertEqual(data["messages"][-1]["content"], "Hello <script>alert(1)</script>")
            self.assertTrue(any("IST" in ev["created_at_ist"] for ev in data["timeline"]))

    def test_redesigned_ui_kpis_svg_charts_drawer_and_confirmed_switch(self) -> None:
        class _NoCallLLM:
            def extract(self, *args, **kwargs):
                raise AssertionError("LLM must not be called")

        engine = ConversationEngine(tms_client=self.tms_client, store=self.store, llm=_NoCallLLM())
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_UI_1",
                "awb": "AWB_UI_1",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "Asha", "phone": "9876500009", "preferred_language": "en"},
                "address": {"line1": "12 MG Road", "city": "Mumbai", "pincode": "400001"},
            }
        ]
        cid = engine.start_conversation(awb="AWB_UI_1", tms_api_key="k-ui")["conversation_id"]
        self.store.update_conversation(cid, needs_ops=True)

        app = create_app(engine=engine, store=self.store, ops_password="secret-ops-pass")
        with TestClient(app, base_url="https://testserver") as client:
            client.post("/ops/login", data={"password": "secret-ops-pass"}, follow_redirects=False)
            r = client.get("/ops")
            self.assertEqual(r.status_code, 200)
            html_body = r.text

            # Short KPI labels + tags + N/A tooltips
            for label in (
                "Contacted",
                "Resolved",
                "Scheduled",
                "Scheduled %",
                "Rescued",
                "Needs attention",
                "Median time",
                "AI cost",
                "proxy",
                "Estimate",
                "N/A",
            ):
                self.assertIn(label, html_body)

            # Inline SVG charts, no external chart libraries
            self.assertIn("Outcomes", html_body)
            self.assertIn("Failure reasons", html_body)
            self.assertIn("Languages", html_body)
            self.assertIn("<svg", html_body)
            self.assertNotIn("chart.js", html_body.lower())

            # Right drawer, close button, mobile full-width, timeline tab, confirmed switch
            self.assertIn("ops-detail-panel", html_body)
            self.assertIn("Close drawer", html_body)
            self.assertIn("100vw", html_body)
            self.assertIn("tab-btn-timeline", html_body)
            self.assertIn('role="switch"', html_body)
            self.assertIn("ops-takeover-switch", html_body)
            self.assertNotIn('class="drawer open"', html_body)

            # ?cid= opens the drawer
            r_open = client.get(f"/ops?cid={cid}")
            self.assertEqual(r_open.status_code, 200)
            self.assertIn('class="drawer open"', r_open.text)

            # Home page (GET /) shows app info, /ops and /health links, and chat-link instructions
            r_home = client.get("/")
            self.assertEqual(r_home.status_code, 200)
            self.assertIn("/ops", r_home.text)
            self.assertIn("/health", r_home.text)
            self.assertIn("/api/ops/shipments/{awb}/chat-link", r_home.text)
