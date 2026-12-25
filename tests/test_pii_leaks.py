"""Tests verifying zero PII leaks to the LLM or logs across phone formats, addresses, and all states."""

from __future__ import annotations

from datetime import datetime, timezone
import os
import tempfile
import unittest

from dellivery_tms.client import TMSClient
from ndr_agent.engine import ConversationEngine
from ndr_agent.llm import ExtractionResult
from ndr_agent.storage import SQLiteAgentStore
from tests.fake_tms import FakeTMSServer


FIXED_NOW_UTC = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)


class _RecordingFakeLLM:
    def __init__(self) -> None:
        self.received: list[str] = []

    def extract(self, masked_text: str, *, state: str, proposed_date=None, proposed_slot=None) -> ExtractionResult:
        self.received.append(masked_text)
        low = masked_text.lower()
        if "kal shaam" in low:
            return ExtractionResult(intent="provide_slot", day_offset=1, slot="evening")
        if "tomorrow" in low:
            return ExtractionResult(intent="provide_slot", day_offset=1, slot="morning")
        return ExtractionResult(intent="question")


class PIILeakProtectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "pii_test.db")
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

    def _new_engine_and_conv(self, *, lang: str = "en") -> tuple[ConversationEngine, _RecordingFakeLLM, str]:
        self.tms_server.ndr_items = [
            {
                "ndr_id": "NDR_PII_1",
                "awb": "AWB_PII_1",
                "brand": "boAt",
                "status": "open",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
                "customer": {"name": "Meera Nair", "phone": "9811122233", "preferred_language": lang},
                "address": {"line1": "99 Old Lane", "city": "Mumbai", "pincode": "400001"},
            }
        ]
        llm = _RecordingFakeLLM()
        engine = ConversationEngine(
            tms_client=self.tms_client,
            store=self.store,
            llm=llm,
            now_fn=lambda: FIXED_NOW_UTC,
        )
        cid = engine.start_conversation(awb="AWB_PII_1", tms_api_key="k-pii")["conversation_id"]
        return engine, llm, cid

    def test_masks_separated_indian_script_and_spelled_out_phones_and_never_logs_text(self) -> None:
        engine, llm, cid = self._new_engine_and_conv()
        phone_messages = [
            ("Call me at 98765 43210 tomorrow", "98765"),
            ("Reach me on 987-654-3210 tomorrow", "654"),
            ("My alt is 987.654.3210 tomorrow", "3210"),
            ("Use (987) 654-3210 or +91 (987) 654-3210 tomorrow", "987"),
            ("मेरा नंबर ९८७६५ ४३२१० है कल सुबह", "९८७६५"),
            ("என் எண் ௯௮௭௬௫ ௪௩௨௧௦ நாளை", "௯௮௭௬௫"),
            ("My number is nine eight seven six five four three two one zero tomorrow", "seven"),
            ("Number nau aath saat chhe paanch chaar teen do ek shunya kal", "paanch"),
            ("नंबर नौ आठ सात छह पांच चार तीन दो एक शून्य कल", "पांच"),
            ("எண் ஒன்பது எட்டு ஏழு ஆறு ஐந்து நான்கு மூன்று இரண்டு ஒன்று பூஜ்ஜியம் நாளை", "ஒன்பது"),
        ]
        with self.assertLogs("ndr_agent.engine", level="INFO") as cm:
            for msg, leaked_token in phone_messages:
                engine.handle_message(conversation_id=cid, text=msg)
                self.assertGreaterEqual(len(llm.received), 1)
                last_prompt = llm.received[-1]
                self.assertIn("[PHONE]", last_prompt)
                self.assertNotIn(leaked_token, last_prompt)

        logs_joined = "\n".join(cm.output)
        self.assertNotIn("[PHONE]", logs_joined)
        self.assertNotIn("tomorrow", logs_joined)
        self.assertNotIn("98765", logs_joined)

    def test_address_check_runs_in_all_states_including_awaiting_confirmation(self) -> None:
        engine, llm, cid = self._new_engine_and_conv()

        # First move to AWAITING_CONFIRMATION
        r1 = engine.handle_message(conversation_id=cid, text="tomorrow morning")
        self.assertIn("confirm", r1["messages"][0]["text"].lower())
        calls_before = len(llm.received)

        # Send broad made-up addresses while in AWAITING_CONFIRMATION -> NEVER sent to LLM!
        made_up_addresses = [
            "Deliver to Shanti Colony, behind Green Park",
            "Send to Patel Nagar, opposite Metro Gate",
            "Drop at 45 Apex Office, near Lotus Shop",
            "Kiran Nivas, opposite Central Mall",
            "राधा नगर कॉलोनी, मंदिर के पीछे",
            "அண்ணா நகர் கடை எதிரில்",
        ]
        for addr in made_up_addresses:
            eng_a, llm_a, cid_addr = self._new_engine_and_conv()
            eng_a.handle_message(conversation_id=cid_addr, text="tomorrow morning")
            before = len(llm_a.received)
            eng_a.handle_message(conversation_id=cid_addr, text=addr)
            self.assertEqual(len(llm_a.received), before, f"Address leaked to LLM: {addr}")

        # Verify original conversation in AWAITING_CONFIRMATION also blocks address from LLM
        engine.handle_message(conversation_id=cid, text="Deliver to Shanti Colony, behind Green Park")
        self.assertEqual(len(llm.received), calls_before)

    def test_kal_shaam_ko_aa_jana_still_understood(self) -> None:
        engine, llm, cid = self._new_engine_and_conv(lang="hinglish")
        r = engine.handle_message(conversation_id=cid, text="kal shaam ko aa jana")
        self.assertEqual(len(llm.received), 1)
        self.assertIn("Thu, 24 Dec", r["messages"][0]["text"])
        self.assertIn("shaam", r["messages"][0]["text"])

    def test_ordinary_replies_not_blocked_and_structured_addresses_blocked_all_languages(self) -> None:
        from ndr_agent.address_parser import looks_like_address
        from ndr_agent.engine import STATE_AWAITING_ADDRESS, STATE_AWAITING_CONFIRMATION

        # 1. Ordinary replies in all 4 languages (including single generic words) must NOT look like addresses
        ordinary_replies = [
            "I was in office, come tomorrow evening",
            "shop band tha, parso aana",
            "I will pay online, I was not near my phone",
            "कल शाम को ऑफिस के बाद",
            "நாளை அலுவலகம் முடிந்து மாலை",
            "I left my bag behind in the shop, come tomorrow",
            "Aaj shop par rush hai, kal subah aao",
            "दुकान के पास नेटवर्क नहीं था, कल दोपहर",
            "கடை மூடியிருந்தது, நாளை காலை வாருங்கள்",
        ]
        for msg in ordinary_replies:
            self.assertFalse(looks_like_address(msg), f"False positive address: {msg}")

        # 2. Structured addresses in all 4 languages MUST be blocked from the LLM
        structured_addresses = [
            "12 MG Road Indiranagar",
            "12/4 Anna Salai",
            "14/2 Gandhi Marg",
            "7/3 Subhash Gali",
            "9/1 Main Street",
            "Lakshmi Nivas, behind the temple",
            "Green Park colony",
            "Sharma Traders, station ke saamne",
            "Verma Sweets, bus stand ke paas",
            "Sector 14, Patel Nagar, 110001",
            "Gali no 4, Azad Nagar, 400001",
            "मकान 15, शांति कॉलोनी, मंदिर के पीछे",
            "18 गांधी नगर, सेक्टर 3",
            "वर्मा मेडिकल, अस्पताल के सामने",
            "42 அண்ணா நகர், பின்கோடு 600001",
            "லட்சுமி நிவாஸ், 2வது தெரு",
            "ஸ்ரீ முருகன் டெக்ஸ்டைல்ஸ், கோயில் அருகில்",
        ]
        for addr in structured_addresses:
            self.assertTrue(looks_like_address(addr), f"Missed address: {addr}")
            eng, llm, cid = self._new_engine_and_conv()
            eng.handle_message(conversation_id=cid, text=addr)
            self.assertEqual(len(llm.received), 0, f"Structured address reached LLM: {addr}")
            # Chat wasn't collecting an address and customer didn't ask for one -> don't enter AWAITING_ADDRESS
            self.assertNotEqual(self.store.get_conversation(cid).state, STATE_AWAITING_ADDRESS)

        # 3. Blocked message that contains date/slot reads them in code without LLM & without address change
        eng2, llm2, cid2 = self._new_engine_and_conv()
        r_slot = eng2.handle_message(conversation_id=cid2, text="Deliver tomorrow evening to 12 MG Road Indiranagar")
        self.assertEqual(len(llm2.received), 0)
        self.assertEqual(self.store.get_conversation(cid2).state, STATE_AWAITING_CONFIRMATION)
        self.assertIn("Thu, 24 Dec", r_slot["messages"][0]["text"])

        # 4. Explicit request to change address DOES start address flow without calling LLM
        eng3, llm3, cid3 = self._new_engine_and_conv()
        r_chg = eng3.handle_message(
            conversation_id=cid3,
            text="Change address to 12 MG Road Indiranagar, near Metro Gate, 400001",
        )
        self.assertEqual(len(llm3.received), 0)
        self.assertEqual(self.store.get_conversation(cid3).state, STATE_AWAITING_CONFIRMATION)
        self.assertIn("400001", r_chg["messages"][0]["text"])
