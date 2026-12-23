"""Offline tests for automatic NDR outreach, 2h reminders, ops handoff, and rate-limit priority."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import tempfile
import unittest

from dellivery_tms import TMSClient
from ndr_agent.engine import (
    STATE_CLOSED_POLITELY,
    STATE_CONFIRMED,
    STATE_NEEDS_OPS,
    STATE_OPTED_OUT,
    ConversationEngine,
)
from ndr_agent.llm import ExtractionResult
from ndr_agent.outreach import OutreachWorker, is_auto_outreach_enabled
from ndr_agent.pii import hash_phone
from ndr_agent.storage import SQLiteAgentStore
from tests.fake_tms import FakeTMSServer, FaultRule


class DummyNoCallLLM:
    def extract(self, *args, **kwargs):
        raise AssertionError("Outreach must never call the LLM")


class OutreachTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "outreach.db"
        self.tms_server = FakeTMSServer()
        self.tms_server.start()
        self.clock = [datetime(2026, 12, 23, 10, 0, 0, tzinfo=timezone.utc)]

        self.tms_client = TMSClient(
            self.tms_server.base_url,
            db_path=self.db_path,
            max_rpm=30,
            max_retries=0,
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

    def test_auto_outreach_env_off_by_default(self) -> None:
        prev = os.environ.pop("AUTO_OUTREACH", None)
        try:
            self.assertFalse(is_auto_outreach_enabled())
            os.environ["AUTO_OUTREACH"] = "true"
            self.assertTrue(is_auto_outreach_enabled())
        finally:
            if prev is None:
                os.environ.pop("AUTO_OUTREACH", None)
            else:
                os.environ["AUTO_OUTREACH"] = prev

    def test_pagination_newest_first_max_new_opted_out_skip_and_no_secret_stored(self) -> None:
        # Seed 55 open NDRs (spans 2 pages at per_page=50) with increasing attempted_at
        opted_phone = "9999900054"
        self.store.mark_phone_opted_out(hash_phone(opted_phone), awb="AWB_OLD_OPT", reason="STOP")

        items = []
        base_dt = datetime(2026, 12, 23, 1, 0, 0, tzinfo=timezone.utc)
        for i in range(55):
            items.append(
                {
                    "ndr_id": f"NDR_{i:03d}",
                    "awb": f"AWB_{i:03d}",
                    "brand": "Wakefit",
                    "status": "open",
                    "attempt_no": 1,
                    "attempted_at": (base_dt + timedelta(minutes=i)).isoformat(),
                    "reason_code": "CUSTOMER_NOT_REACHABLE",
                    "customer": {
                        "name": f"Cust {i}",
                        "phone": opted_phone if i == 54 else f"980000{i:04d}",
                        "preferred_language": "en",
                    },
                    "address": {"line1": "10 St", "city": "Pune", "pincode": "411001"},
                }
            )
        self.tms_server.ndr_items = items

        worker = OutreachWorker(
            tms_client=self.tms_client,
            store=self.store,
            api_key_fn=lambda: "super-secret-outreach-key",
            now_fn=lambda: self.clock[0],
            max_new_per_cycle=5,
            reserve_for_live=5,
        )
        stats1 = worker.run_once()
        # 54 is opted-out (skipped), so newest 5 non-opted-out are 53, 52, 51, 50, 49
        self.assertEqual(stats1["started"], 5)
        jobs = self.store.list_active_outreach_jobs()
        started_awbs = {j.awb for j, _ in jobs}
        self.assertEqual(started_awbs, {"AWB_053", "AWB_052", "AWB_051", "AWB_050", "AWB_049"})
        self.assertNotIn("AWB_054", started_awbs)

        # Simulate app restart -> running again with same DB starts next 5, never duplicates 49..53
        self.store.close()
        self.store = SQLiteAgentStore(self.db_path)
        worker2 = OutreachWorker(
            tms_client=self.tms_client,
            store=self.store,
            api_key_fn=lambda: "super-secret-outreach-key",
            now_fn=lambda: self.clock[0],
            max_new_per_cycle=5,
            reserve_for_live=5,
        )
        stats2 = worker2.run_once()
        self.assertEqual(stats2["started"], 5)
        self.assertEqual(len(self.store.list_active_outreach_jobs()), 10)

        # Raw TMS_API_KEY must never appear in SQLite
        self.assertNotIn(b"super-secret-outreach-key", self.db_path.read_bytes())

    def test_2h_reminder_then_2h_ops_handoff_and_no_duplicates(self) -> None:
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_R1",
                "awb": "AWB_REMIND",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "attempted_at": self.clock[0].isoformat(),
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "A", "phone": "9811111111", "preferred_language": "en"},
                "address": {"line1": "10 St", "city": "Pune", "pincode": "411001"},
            }
        ]
        worker = OutreachWorker(
            tms_client=self.tms_client,
            store=self.store,
            api_key_fn=lambda: "k-remind",
            now_fn=lambda: self.clock[0],
            reminder_wait_seconds=7200,
            ops_handoff_wait_seconds=7200,
        )
        self.assertEqual(worker.run_once()["started"], 1)

        # Before 2h -> no reminder
        self.clock[0] += timedelta(minutes=119)
        self.assertEqual(worker.run_once()["reminded"], 0)

        # At 2h -> 1 reminder sent
        self.clock[0] += timedelta(minutes=1)
        self.assertEqual(worker.run_once()["reminded"], 1)
        self.assertEqual(worker.run_once()["reminded"], 0)  # no duplicate reminder

        # After 2 more hours -> flagged for ops
        self.clock[0] += timedelta(hours=2)
        self.assertEqual(worker.run_once()["ops_flagged"], 1)
        self.assertEqual(worker.run_once()["ops_flagged"], 0)

        events = [e.event_type for e in self.store.get_shipment_timeline("AWB_REMIND")]
        self.assertEqual(events, ["conversation_started", "reminder_sent", "flagged_for_ops"])

    def test_mid_conversation_silence_and_excluded_states(self) -> None:
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_M1",
                "awb": "AWB_MID",
                "brand": "Plum",
                "status": "open",
                "attempt_no": 1,
                "attempted_at": self.clock[0].isoformat(),
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "B", "phone": "9822222222", "preferred_language": "en"},
                "address": {"line1": "10 St", "city": "Pune", "pincode": "411001"},
            },
            {
                "ndr_id": "NDR_H1",
                "awb": "AWB_HUMAN",
                "brand": "Plum",
                "status": "open",
                "attempt_no": 1,
                "attempted_at": self.clock[0].isoformat(),
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "C", "phone": "9833333333", "preferred_language": "en"},
                "address": {"line1": "10 St", "city": "Pune", "pincode": "411001"},
            },
        ]
        worker = OutreachWorker(
            tms_client=self.tms_client,
            store=self.store,
            api_key_fn=lambda: "k-mid",
            now_fn=lambda: self.clock[0],
            reminder_wait_seconds=7200,
            ops_handoff_wait_seconds=7200,
        )
        self.assertEqual(worker.run_once()["started"], 2)

        jobs = {j.awb: (j, c) for j, c in self.store.list_active_outreach_jobs()}
        cid_mid = jobs["AWB_MID"][1].conversation_id
        cid_human = jobs["AWB_HUMAN"][1].conversation_id

        # Mark AWB_HUMAN as human_takeover -> never gets reminders or auto-ops flag
        self.store.update_conversation(cid_human, human_takeover=True)

        # Customer replies to AWB_MID then goes silent mid-conversation
        class SlotLLM:
            def extract(self, *args, **kwargs):
                return ExtractionResult(intent="provide_slot", day_offset=1)

        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=SlotLLM(),
            now_fn=lambda: self.clock[0],
        )
        with engine._global_lock:
            engine._api_keys[cid_mid] = "k-mid"
        engine.handle_message(conversation_id=cid_mid, text="tomorrow")

        # Advance 2 hours -> AWB_MID flagged for ops due to mid-conversation silence; AWB_HUMAN untouched
        self.clock[0] += timedelta(hours=2)
        res = worker.run_once()
        self.assertEqual(res["ops_flagged"], 1)
        self.assertEqual(res["reminded"], 0)
        self.assertEqual(self.store.get_conversation(cid_mid).state, STATE_NEEDS_OPS)
        self.assertEqual(self.store.get_conversation(cid_human).state, "AWAITING_SLOT")

    def test_live_chat_priority_budget_and_resilience_on_tms_error(self) -> None:
        # Fill 22/30 slots in the current window so reserve_for_live=10 blocks background polling
        key = "k-budget"
        for _ in range(22):
            self.tms_client.get_shipment("ANY", api_key=key)

        worker = OutreachWorker(
            tms_client=self.tms_client,
            store=self.store,
            api_key_fn=lambda: key,
            now_fn=lambda: self.clock[0],
            reserve_for_live=10,
        )
        stats = worker.run_once()
        self.assertEqual(stats["skipped_budget"], 1)
        self.assertEqual(stats["started"], 0)

        # Also verify a 500 error on /v1/ndr never crashes run_once()
        self.tms_server.faults[("GET", "/v1/ndr")].append(FaultRule(kind="status", status=500))
        worker_err = OutreachWorker(
            tms_client=self.tms_client,
            store=self.store,
            api_key_fn=lambda: "k-other",
            now_fn=lambda: self.clock[0],
            reserve_for_live=5,
        )
        stats_err = worker_err.run_once()
        self.assertEqual(stats_err["started"], 0)


    def test_cursor_resumes_across_cycles_and_checks_last_pages_after_full_pass(self) -> None:
        # 120 open NDRs = 3 pages (50, 50, 20). With max_rpm=30 and reserve_for_live=29,
        # background budget allows 1 page per cycle (never blocking live chats).
        items = [
            {
                "ndr_id": f"NDR_CUR_{i:03d}",
                "awb": f"AWB_CUR_{i:03d}",
                "brand": "Wakefit",
                "status": "open",
                "attempt_no": 1,
                "attempted_at": (self.clock[0] + timedelta(minutes=i)).isoformat(),
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": f"U{i}", "phone": f"987000{i:04d}", "preferred_language": "en"},
                "address": {"line1": "10 St", "city": "Pune", "pincode": "411001"},
            }
            for i in range(120)
        ]
        self.tms_server.ndr_items = items

        worker = OutreachWorker(
            tms_client=self.tms_client,
            store=self.store,
            api_key_fn=lambda: "k-cursor",
            now_fn=lambda: self.clock[0],
            max_new_per_cycle=2,
            reserve_for_live=29,  # 30 - 29 = 1 request per 60s window
        )

        # Cycle 1: reads page 1, hits budget before page 2 -> saves next_page=2
        s1 = worker.run_once()
        self.assertEqual(s1["skipped_budget"], 1)
        c1 = self.store.get_outreach_cursor()
        self.assertEqual(c1.next_page, 2)
        self.assertFalse(c1.full_pass_done)

        # Advance 61s -> Cycle 2: reads page 2 -> saves next_page=3
        self.clock[0] += timedelta(seconds=61)
        # Reset limiter window using clock_fn? Limiter uses time.monotonic by default;
        # use a fresh TMSClient with controllable monotonic clock for deterministic window reset!
        self.tms_client.close()
        mono = [100.0]
        self.tms_client = TMSClient(
            self.tms_server.base_url,
            db_path=self.db_path,
            max_rpm=30,
            max_retries=0,
            backoff_base=0.01,
            backoff_jitter=0.0,
            timeout=1.0,
            clock_fn=lambda: mono[0],
            wall_clock_fn=lambda: self.clock[0],
        )
        worker._tms = self.tms_client
        # Clear cursor and run 3 cycles cleanly with controllable monotonic clock
        self.store.save_outreach_cursor(next_page=1, last_total_pages=1, full_pass_done=False)

        self.tms_server.requests.clear()
        s_p1 = worker.run_once()
        self.assertEqual(s_p1["skipped_budget"], 1)
        self.assertEqual(self.store.get_outreach_cursor().next_page, 2)

        mono[0] += 61.0
        s_p2 = worker.run_once()
        self.assertEqual(s_p2["skipped_budget"], 1)
        self.assertEqual(self.store.get_outreach_cursor().next_page, 3)

        mono[0] += 61.0
        s_p3 = worker.run_once()
        self.assertEqual(s_p3["skipped_budget"], 0)
        c_done = self.store.get_outreach_cursor()
        self.assertTrue(c_done.full_pass_done)
        self.assertEqual(c_done.last_total_pages, 3)

        # Now add a brand-new NDR at the end (page 3) and give full budget (reserve=0).
        # Next cycle must check tail pages (starting at page 2) and pick up AWB_CUR_NEW immediately!
        items.append(
            {
                "ndr_id": "NDR_CUR_NEW",
                "awb": "AWB_CUR_NEW",
                "brand": "Wakefit",
                "status": "open",
                "attempt_no": 1,
                "attempted_at": (self.clock[0] + timedelta(minutes=999)).isoformat(),
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "New", "phone": "9879999999", "preferred_language": "en"},
                "address": {"line1": "10 St", "city": "Pune", "pincode": "411001"},
            }
        )
        worker.reserve_for_live = 0
        mono[0] += 61.0
        self.tms_server.requests.clear()
        s_tail = worker.run_once()
        self.assertGreaterEqual(s_tail["started"], 1)
        fetched_pages = [r.query.get("page", ["?"])[0] for r in self.tms_server.requests if r.path == "/v1/ndr"]
        self.assertEqual(fetched_pages, ["2", "3"])
        self.assertIsNotNone(self.store.get_latest_conversation_by_awb("AWB_CUR_NEW"))
