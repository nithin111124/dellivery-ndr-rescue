"""Unit tests for Hindi, Hinglish, Tamil, sticky language switching, and Indian digits."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from dellivery_tms import TMSClient
from ndr_agent.engine import STATE_CONFIRMED, STATE_NEEDS_OPS, STATE_OPTED_OUT, ConversationEngine
from ndr_agent.i18n import detect_language_update, normalize_preferred_language
from ndr_agent.llm import ExtractionResult, LLMExtractionError, LLMRateLimitError
from ndr_agent.pii import PIIMasker, hash_phone, normalize_digits
from ndr_agent.storage import SQLiteAgentStore
from tests.fake_tms import FakeTMSServer

FIXED_NOW_UTC = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)


class MultilingualFakeLLM:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def extract(self, masked_text: str, *, state: str, proposed_date=None, proposed_slot=None) -> ExtractionResult:
        self.calls.append(masked_text)
        low = masked_text.lower()
        if "parso" in low or "परसों" in masked_text:
            return ExtractionResult(intent="provide_slot", day_offset=2, slot="evening")
        if "kal" in low or "कल" in masked_text or "நாளை" in masked_text:
            return ExtractionResult(intent="provide_slot", day_offset=1, slot="morning")
        if any(w in low for w in ("haan", "theek hai", "sahi hai", "ok", "yes")) or any(
            w in masked_text for w in ("हाँ", "जी", "आमा", "ஆமா", "சரி", "ஆம்")
        ):
            if "lekin" in low or "लेकिन" in masked_text or "ஆனால்" in masked_text:
                return ExtractionResult(intent="change_or_condition", slot="evening", has_condition=True)
            return ExtractionResult(intent="confirm_yes")
        return ExtractionResult(intent="question")


class MultilingualTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "multi.db"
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

    def test_sticky_language_and_loanwords_and_bare_ok_stop(self) -> None:
        self.assertEqual(normalize_preferred_language(None), "en")
        self.assertEqual(normalize_preferred_language("hi"), "hi")
        self.assertEqual(normalize_preferred_language("ta"), "ta")

        # Bare ok / STOP / loanwords must not switch language
        self.assertEqual(detect_language_update("ok", "hi"), "hi")
        self.assertEqual(detect_language_update("STOP", "ta"), "ta")
        self.assertEqual(detect_language_update("address", "hinglish"), "hinglish")
        self.assertEqual(detect_language_update("COD delivery", "hi"), "hi")

        # Clear signal switches language
        self.assertEqual(detect_language_update("Main ghar pe nahi tha", "en"), "hinglish")
        self.assertEqual(detect_language_update("कल सुबह आइए", "en"), "hi")
        self.assertEqual(detect_language_update("நாளை காலை வாருங்கள்", "en"), "ta")

    def test_indian_script_digits_and_multilingual_pii_masking(self) -> None:
        self.assertEqual(normalize_digits("५६००३८"), "560038")
        self.assertEqual(normalize_digits("௫௬௦௦௩௮"), "560038")
        self.assertEqual(hash_phone("९८७६५४३२१०"), hash_phone("9876543210"))

        masker = PIIMasker(name="राजेश शर्मा", phone="9876543210", address_parts=("गांधी नगर", "560038"))
        masked = masker.mask("मेरा नाम राजेश शर्मा है, फोन ९८७६५४३२१०, पता गांधी नगर, पिनकोड ५६००३८")
        self.assertNotIn("राजेश शर्मा", masked)
        self.assertNotIn("9876543210", masked)
        self.assertNotIn("गांधी नगर", masked)
        self.assertNotIn("560038", masked)
        self.assertIn("[NAME]", masked)
        self.assertIn("[PHONE]", masked)
        self.assertTrue("[PINCODE]" in masked or "[ADDRESS]" in masked)

    def test_hinglish_tamil_and_indian_digit_pincode_never_calls_llm_for_address(self) -> None:
        awb = "AWB_HI_ADDR"
        self.tms_server.pincodes["400021"] = {"pincode": "400021", "valid": True, "serviceable": True, "city": "Mumbai"}
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_HI_1",
                "awb": awb,
                "brand": "Plum",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "ADDRESS_ISSUE",
                "customer": {"name": "Amit", "phone": "9811111111", "preferred_language": "hi"},
                "address": {"line1": "10 Old", "city": "Mumbai", "pincode": "400001"},
            }
        ]
        llm = MultilingualFakeLLM()
        engine = ConversationEngine(tms_client=self.tms_client, store=self.store, llm=llm, now_fn=lambda: FIXED_NOW_UTC)
        cid = engine.start_conversation(awb=awb, tms_api_key="k1")["conversation_id"]

        # Address with Devanagari digits -> parsed locally, NEVER sent to LLM
        r1 = engine.handle_message(conversation_id=cid, text="फ्लैट 302, शांति अपार्टमेंट्स, एसबीआई एटीएम के पास, पिनकोड ४०००२१")
        self.assertEqual(len(llm.calls), 0)
        self.assertIn("400021", r1["messages"][0]["text"])

        # Confirm with Hindi "हाँ" (handled deterministically without LLM)
        r2 = engine.handle_message(conversation_id=cid, text="हाँ")
        self.assertEqual(len(llm.calls), 0)
        self.assertIn("सेव हो गया", r2["messages"][0]["text"])

        # Follow up with Hinglish "parso shaam" -> switches to hinglish, then "haan"
        r3 = engine.handle_message(conversation_id=cid, text="parso shaam ko bhej do")
        self.assertIn("Fri, 25 Dec", r3["messages"][0]["text"])
        r4 = engine.handle_message(conversation_id=cid, text="haan")
        self.assertEqual(self.store.get_conversation(cid).state, STATE_CONFIRMED)

    def test_tamil_confirmation_and_dont_stop_not_opt_out(self) -> None:
        awb = "AWB_TA_1"
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_TA_1",
                "awb": awb,
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "Karthik", "phone": "9822222222", "preferred_language": "ta"},
                "address": {"line1": "5 Anna Salai", "city": "Chennai", "pincode": "600001"},
            }
        ]
        llm = MultilingualFakeLLM()
        engine = ConversationEngine(tms_client=self.tms_client, store=self.store, llm=llm, now_fn=lambda: FIXED_NOW_UTC)
        cid = engine.start_conversation(awb=awb, tms_api_key="k2")["conversation_id"]

        r1 = engine.handle_message(conversation_id=cid, text="Don't stop the delivery, நாளை காலை வாருங்கள்")
        self.assertIn("வியாழன், 24 டிச", r1["messages"][0]["text"])
        r2 = engine.handle_message(conversation_id=cid, text="சரி")
        self.assertEqual(self.store.get_conversation(cid).state, STATE_CONFIRMED)


    def test_opt_out_wins_over_abuse_and_llm_429_timeout_fallback(self) -> None:
        # 1. Opt-out wins over abuse in the same message
        awb1 = "AWB_OPT_ABUSE"
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_OA_1",
                "awb": awb1,
                "brand": "Plum",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "Sam", "phone": "9855511122", "preferred_language": "en"},
                "address": {"line1": "1 Rd", "city": "Pune", "pincode": "411001"},
            }
        ]
        llm = MultilingualFakeLLM()
        engine = ConversationEngine(tms_client=self.tms_client, store=self.store, llm=llm, now_fn=lambda: FIXED_NOW_UTC)
        cid1 = engine.start_conversation(awb=awb1, tms_api_key="k3")["conversation_id"]
        r_oa = engine.handle_message(conversation_id=cid1, text="You idiots, stop sending messages!")
        self.assertEqual(self.store.get_conversation(cid1).state, STATE_OPTED_OUT)
        self.assertIn("opted out", r_oa["messages"][0]["text"].lower())

        # 2. When LLM raises 429/timeout: nothing written, clear yes/no/STOP still work, repeated failures flag ops
        class DownLLM:
            def __init__(self, exc):
                self.exc = exc

            def extract(self, *args, **kwargs):
                raise self.exc

        awb2 = "AWB_DOWN_LLM"
        self.tms_server.ndr_items[0]["awb"] = awb2
        self.tms_server.ndr_items[0]["customer"]["phone"] = "9855599988"
        down_engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=DownLLM(LLMRateLimitError("429")),
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid2 = down_engine.start_conversation(awb=awb2, tms_api_key="k4")["conversation_id"]

        # 1st LLM 429 on ambiguous message -> asks again, nothing written
        down_engine.handle_message(conversation_id=cid2, text="tomorrow or Friday?")
        self.assertEqual(self.tms_server.reattempt_count(awb2), 0)
        # 2nd LLM 429 on ambiguous message -> flags chat for ops!
        r_ops = down_engine.handle_message(conversation_id=cid2, text="morning or evening?")
        self.assertEqual(self.store.get_conversation(cid2).state, STATE_NEEDS_OPS)
        self.assertTrue(self.store.get_conversation(cid2).needs_ops)
        self.assertIn("ops team", r_ops["messages"][0]["text"].lower())
        self.assertEqual(self.tms_server.reattempt_count(awb2), 0)

        # Clear yes/no in AWAITING_CONFIRMATION still works even when LLM times out
        awb3 = "AWB_YES_NO_DOWN"
        self.tms_server.ndr_items[0]["awb"] = awb3
        self.tms_server.ndr_items[0]["customer"]["phone"] = "9855577766"
        mixed_engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid3 = mixed_engine.start_conversation(awb=awb3, tms_api_key="k5")["conversation_id"]
        mixed_engine.handle_message(conversation_id=cid3, text="kal subah")
        # Swap LLM to always-timeout DownLLM before clear "no" and clear "yes"
        mixed_engine._llm = DownLLM(LLMExtractionError("timeout"))
        r_no = mixed_engine.handle_message(conversation_id=cid3, text="nahi")
        self.assertEqual(self.tms_server.reattempt_count(awb3), 0)
        self.assertIn("समझ" if "समझ" in r_no["messages"][0]["text"] else "din", r_no["messages"][0]["text"].lower())
        # Re-propose using working LLM, then confirm with clear yes while LLM is down
        mixed_engine._llm = llm
        mixed_engine.handle_message(conversation_id=cid3, text="kal subah")
        mixed_engine._llm = DownLLM(LLMExtractionError("timeout"))
        mixed_engine.handle_message(conversation_id=cid3, text="haan")
        self.assertEqual(self.store.get_conversation(cid3).state, STATE_CONFIRMED)
        self.assertEqual(self.tms_server.reattempt_count(awb3), 1)

    def test_localized_slots_in_replies_while_keeping_english_internally_and_in_tms(self) -> None:
        from ndr_agent.templates import localize_slot, render_template

        self.assertEqual(localize_slot("morning", "en"), "morning")
        self.assertEqual(localize_slot("morning", "hinglish"), "subah")
        self.assertEqual(localize_slot("afternoon", "hinglish"), "dopahar")
        self.assertEqual(localize_slot("evening", "hinglish"), "shaam")
        self.assertEqual(localize_slot("evening", "hi"), "शाम")
        self.assertEqual(localize_slot("morning", "ta"), "காலை")
        self.assertIn("subah, dopahar, ya shaam", render_template("hinglish", "ask_slot_both"))

        llm = MultilingualFakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )
        # Hindi conversation: reply uses शाम, but DB & TMS receive "evening"
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_HI_SLOT",
                "awb": "AWB_HI_SLOT",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "Raj", "phone": "9812345678", "preferred_language": "hi"},
                "address": {"line1": "1 Road", "city": "Delhi", "pincode": "110001"},
            }
        ]
        cid = engine.start_conversation(awb="AWB_HI_SLOT", tms_api_key="k-hi")["conversation_id"]
        r1 = engine.handle_message(conversation_id=cid, text="कल सुबह")
        self.assertIn("सुबह", r1["messages"][0]["text"])
        self.assertNotIn("morning", r1["messages"][0]["text"])

        r2 = engine.handle_message(conversation_id=cid, text="हाँ")
        self.assertIn("सुबह", r2["messages"][0]["text"])
        self.assertNotIn("morning", r2["messages"][0]["text"])
        self.assertEqual(self.store.get_conversation(cid).proposed_slot, "morning")
        reattempts = [r for r in self.tms_server.requests if r.method == "POST" and r.path.endswith("/reattempt")]
        self.assertEqual(reattempts[-1].body["slot"], "morning")
