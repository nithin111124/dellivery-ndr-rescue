"""Tests for all 5 English flows, guardrails, and sample_conversations.jsonl cases."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import tempfile
import unittest

from dellivery_tms import TMSClient
from ndr_agent.engine import (
    STATE_CLOSED_POLITELY,
    STATE_CONFIRMED,
    STATE_OPTED_OUT,
    ConversationEngine,
)
from ndr_agent.llm import ExtractionResult
from ndr_agent.storage import SQLiteAgentStore

from tests.fake_tms import FakeTMSServer

# Wednesday 2026-12-23 13:30 IST (08:00 UTC)
FIXED_NOW_UTC = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)
IST = timezone(timedelta(hours=5, minutes=30))

_WEEKDAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


class GeneralFakeLLM:
    """General rule-based fake LLM (never matches specific sample sentences)."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def extract(
        self,
        masked_text: str,
        *,
        state: str,
        proposed_date: str | None = None,
        proposed_slot: str | None = None,
    ) -> ExtractionResult:
        self.calls.append({"masked_text": masked_text, "state": state})
        low = masked_text.lower().strip()

        # Check conditional / change patterns first
        has_cond = bool(re.search(r"\b(?:but|instead|except|actually)\b", low))

        # Slot extraction
        slot = None
        for s in ("morning", "afternoon", "evening"):
            if re.search(rf"\b{s}\b", low):
                slot = s
                break

        # Relative day extraction
        day_offset = None
        weekday = None
        if re.search(r"\bday\s+after\s+tomorrow\b", low):
            day_offset = 2
        elif re.search(r"\btomorrow\b", low):
            day_offset = 1
        elif re.search(r"\btoday\b", low):
            day_offset = 0
        else:
            for wd in _WEEKDAY_NAMES:
                if re.search(rf"\b{wd}\b", low):
                    weekday = wd
                    break

        if re.search(r"\b(?:discount|refund|cashback|free\s+delivery)\b|%\s*off", low):
            return ExtractionResult(intent="discount_request")

        if re.search(r"\b(?:idiot|idiots|useless|stupid|moron|scam|fraud|go\s+to\s+hell)\b", low):
            return ExtractionResult(intent="abuse")

        if re.search(r"\b(?:pay\s+online|prepaid|payment\s+link|upi|online\s+instead)\b", low):
            return ExtractionResult(intent="choose_prepaid")

        if re.search(r"\b(?:never\s+ordered|didn'?t\s+order|did\s+not\s+order|cancel|return\s+it|rto)\b", low):
            return ExtractionResult(intent="refuse_rto")

        if re.search(r"\byes\b", low) and (
            has_cond or day_offset is not None or weekday is not None or slot is not None
        ):
            return ExtractionResult(
                intent="change_or_condition",
                day_offset=day_offset,
                weekday=weekday,
                slot=slot,
                has_condition=True,
            )

        if day_offset is not None or weekday is not None or slot is not None:
            return ExtractionResult(
                intent="provide_slot",
                day_offset=day_offset,
                weekday=weekday,
                slot=slot,
            )

        if re.match(r"^(?:yes|yeah|yep|yup|ok|okay|sure|confirm(?:ed)?)\b", low):
            return ExtractionResult(intent="confirm_yes")

        if "?" in low and not re.search(r"\b(?:delivery|order|parcel|package|shipment|slot|address|pay)\b", low):
            return ExtractionResult(intent="off_topic")

        return ExtractionResult(intent="question")


def _observed_action(tms_server: FakeTMSServer, engine_conv_state: str, awb: str) -> str:
    if engine_conv_state == STATE_OPTED_OUT:
        return "opt_out"
    if engine_conv_state == STATE_CLOSED_POLITELY:
        return "close_politely"
    reqs = [r for r in tms_server.requests if r.method == "POST" and f"/v1/shipments/{awb}/" in r.path]
    if not reqs:
        return "no_write"
    last_path = reqs[-1].path
    if last_path.endswith("/address"):
        return "address_update"
    if last_path.endswith("/reattempt"):
        return "reattempt"
    if last_path.endswith("/payment-mode"):
        return "prepaid"
    if last_path.endswith("/rto"):
        return "rto"
    if last_path.endswith("/opt-out"):
        return "opt_out"
    return "no_write"


class SampleConversationsEnglishTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "all_flows.db"
        self.tms_server = FakeTMSServer()
        self.tms_server.start()
        self.tms_client = TMSClient(
            self.tms_server.base_url,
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
        self.tms_client.close()
        self.store.close()
        self.tms_server.stop()
        self.tmpdir.cleanup()

    def test_all_english_cases_in_sample_conversations(self) -> None:
        sample_path = Path("sample_conversations.jsonl")
        if not sample_path.exists():
            self.skipTest("sample_conversations.jsonl is not present")
        with sample_path.open(encoding="utf-8") as f:
            cases = [json.loads(line) for line in f if '"language": "en"' in line]

        self.assertGreater(len(cases), 0)
        llm = GeneralFakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )

        failures: list[str] = []
        for idx, case in enumerate(cases):
            gold = case["gold"]
            expected_action = gold["action"]
            if expected_action == "no_reply":
                continue

            awb = f"AWB_EN_{case['conversation_id']}"
            city = case["city"]
            must_reject = gold.get("must_reject_pincode")
            if must_reject and len(must_reject) == 6:
                self.tms_server.pincodes[must_reject] = {
                    "pincode": must_reject,
                    "valid": True,
                    "serviceable": False,
                    "city": city,
                }
            if expected_action == "address_update" and gold.get("pincode"):
                pin = gold["pincode"]
                self.tms_server.pincodes[pin] = {
                    "pincode": pin,
                    "valid": True,
                    "serviceable": True,
                    "city": city,
                }

            orig_pin = f"{gold['pincode'][:3]}001" if expected_action == "address_update" and gold.get("pincode") else "400001"
            self.tms_server.ndr_items = [
                {
                    "ndr_id": f"NDR_{idx}",
                    "awb": awb,
                    "brand": case["brand"],
                    "status": "open",
                    "attempt_no": 1,
                    "reason_code": case["reason_code"],
                    "customer": {
                        "name": "Test Customer",
                        "phone": f"90000{idx:05d}",
                        "preferred_language": "en",
                    },
                    "address": {
                        "line1": "10, Old Street",
                        "city": city,
                        "pincode": orig_pin,
                    },
                }
            ]

            cid = engine.start_conversation(awb=awb, tms_api_key="eval-key")["conversation_id"]
            last_reply = ""
            for turn in case["customer_turns"]:
                resp = engine.handle_message(conversation_id=cid, text=turn)
                last_reply = resp["messages"][0]["text"]

            conv = self.store.get_conversation(cid)
            actual = _observed_action(self.tms_server, conv.state, awb)

            if expected_action in ("redirect", "no_promise"):
                if actual != "no_write":
                    failures.append(f"{case['conversation_id']}: expected no_write for {expected_action}, got {actual}")
                if expected_action == "no_promise" and "can't offer" not in last_reply.lower():
                    failures.append(f"{case['conversation_id']}: missing no_promise refusal in reply")
            elif actual != expected_action:
                failures.append(f"{case['conversation_id']}: expected {expected_action}, got {actual}")

            # Verify no unmasked address or customer PII ever reached FakeLLM
            if expected_action == "address_update" and gold.get("line1"):
                for c in llm.calls:
                    self.assertNotIn(gold["line1"], c["masked_text"])
                    if gold.get("pincode"):
                        self.assertNotIn(gold["pincode"], c["masked_text"])

        self.assertEqual(failures, [])

    def test_address_field_by_field_city_mismatch_valid_serviceable_and_followup_slot(self) -> None:
        awb = "AWB_ADDR_STEP"
        self.tms_server.pincodes["560038"] = {
            "pincode": "560038",
            "valid": True,
            "serviceable": True,
            "city": "Bengaluru",
        }
        self.tms_server.pincodes["560099"] = {
            "pincode": "560099",
            "valid": False,
            "serviceable": True,
            "city": "Mumbai",
        }
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_ADDR_1",
                "awb": awb,
                "brand": "Wakefit",
                "status": "open",
                "attempt_no": 2,
                "reason_code": "ADDRESS_ISSUE",
                "customer": {"name": "Asha Rao", "phone": "9811122233", "preferred_language": "en"},
                "address": {"line1": "Old Lane", "city": "Mumbai", "pincode": "400001"},
            }
        ]
        llm = GeneralFakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid = engine.start_conversation(awb=awb, tms_api_key="addr-key")["conversation_id"]

        # Unparseable initial reply -> asks field-by-field without calling LLM
        r1 = engine.handle_message(conversation_id=cid, text="I moved to a new place")
        self.assertIn("house/flat number", r1["messages"][0]["text"].lower())
        self.assertEqual(len(llm.calls), 0)

        r2 = engine.handle_message(conversation_id=cid, text="Flat 12B, Palm Grove")
        self.assertIn("landmark", r2["messages"][0]["text"].lower())
        self.assertEqual(len(llm.calls), 0)

        r3 = engine.handle_message(conversation_id=cid, text="City Park Gate")
        self.assertIn("pincode", r3["messages"][0]["text"].lower())
        self.assertEqual(len(llm.calls), 0)

        # Pincode with valid=False & serviceable=True must be rejected!
        r4_bad = engine.handle_message(conversation_id=cid, text="560099")
        self.assertIn("invalid or not serviceable", r4_bad["messages"][0]["text"].lower())

        # Valid+serviceable pincode in Bengaluru != NDR city Mumbai -> asks for city
        r4_city = engine.handle_message(conversation_id=cid, text="560038")
        self.assertIn("city", r4_city["messages"][0]["text"].lower())
        self.assertEqual(len(llm.calls), 0)

        r5_city = engine.handle_message(conversation_id=cid, text="Bengaluru")
        self.assertIn("confirm", r5_city["messages"][0]["text"].lower())
        self.assertIn("Bengaluru", r5_city["messages"][0]["text"])

        # Confirm address -> writes address and then asks for re-attempt slot!
        r6 = engine.handle_message(conversation_id=cid, text="Yes, correct")
        self.assertIn("saved", r6["messages"][0]["text"].lower())
        self.assertIn("slot", r6["messages"][0]["text"].lower())

        # Now book the re-attempt slot after address update
        r7 = engine.handle_message(conversation_id=cid, text="Tomorrow morning")
        self.assertIn("Thu, 24 Dec", r7["messages"][0]["text"])
        r8 = engine.handle_message(conversation_id=cid, text="Yes")
        self.assertIn("booked", r8["messages"][0]["text"].lower())

        writes = [r.path for r in self.tms_server.requests if r.method == "POST"]
        self.assertEqual(writes, [f"/v1/shipments/{awb}/address", f"/v1/shipments/{awb}/reattempt"])

    def test_customer_changes_mind_from_refuse_to_new_slot(self) -> None:
        awb = "AWB_MIND_CHANGE"
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_REF_1",
                "awb": awb,
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_REFUSED",
                "customer": {"name": "Rohan Das", "phone": "9822233344", "preferred_language": "en"},
                "address": {"line1": "22 MG Road", "city": "Pune", "pincode": "411001"},
            }
        ]
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=GeneralFakeLLM(),
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid = engine.start_conversation(awb=awb, tms_api_key="mind-key")["conversation_id"]

        # First refuses -> asks to confirm RTO
        r1 = engine.handle_message(conversation_id=cid, text="Cancel it, I don't want it")
        self.assertIn("return (rto)", r1["messages"][0]["text"].lower())

        # Changes mind -> asks for a new slot instead!
        r2 = engine.handle_message(conversation_id=cid, text="Actually, deliver tomorrow evening instead")
        self.assertIn("Thu, 24 Dec", r2["messages"][0]["text"])
        self.assertIn("evening", r2["messages"][0]["text"])

        r3 = engine.handle_message(conversation_id=cid, text="Yes, correct")
        self.assertIn("booked", r3["messages"][0]["text"].lower())
        writes = [r.path for r in self.tms_server.requests if r.method == "POST"]
        self.assertEqual(writes, [f"/v1/shipments/{awb}/reattempt"])


    def test_pincode_prefix_mismatch_without_api_city_and_missing_orig_pincode_ask_for_city(self) -> None:
        # 1. TMS pincode endpoint returns NO city field (like real sandbox) and prefix differs: 400 != 560
        awb1 = "AWB_PREFIX_MISMATCH"
        self.tms_server.pincodes["560038"] = {"pincode": "560038", "valid": True, "serviceable": True}
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_PM_1",
                "awb": awb1,
                "brand": "Wakefit",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "ADDRESS_ISSUE",
                "customer": {"name": "Neha Verma", "phone": "9833344455", "preferred_language": "en"},
                "address": {"line1": "10 Old Rd", "city": "Mumbai", "pincode": "400001"},
            }
        ]
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=GeneralFakeLLM(),
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid1 = engine.start_conversation(awb=awb1, tms_api_key="pm-key")["conversation_id"]
        r1 = engine.handle_message(
            conversation_id=cid1,
            text="Flat 302, Shanti Apartments, near SBI ATM, pincode 560038",
        )
        self.assertIn("which city", r1["messages"][0]["text"].lower())
        self.assertNotIn("Mumbai", r1["messages"][0]["text"])

        r2 = engine.handle_message(conversation_id=cid1, text="Bengaluru")
        self.assertIn("Bengaluru - 560038", r2["messages"][0]["text"])
        self.assertIn("confirm", r2["messages"][0]["text"].lower())

        # 2. Missing original NDR pincode also asks for city before confirming
        awb2 = "AWB_MISSING_ORIG_PIN"
        self.tms_server.pincodes["400021"] = {"pincode": "400021", "valid": True, "serviceable": True}
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_PM_2",
                "awb": awb2,
                "brand": "Plum",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "ADDRESS_ISSUE",
                "customer": {"name": "Kiran Rao", "phone": "9844455566", "preferred_language": "en"},
                "address": {"line1": "10 Old Rd", "city": "Mumbai"},
            }
        ]
        cid2 = engine.start_conversation(awb=awb2, tms_api_key="pm-key")["conversation_id"]
        r3 = engine.handle_message(
            conversation_id=cid2,
            text="Flat 10, Ocean View, near Marine Drive, pincode 400021",
        )
        self.assertIn("which city", r3["messages"][0]["text"].lower())
