from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from ndr_agent.engine import (
    ConversationEngine,
    STATE_CONFIRMED,
    STATE_NEEDS_OPS,
    STATE_OPTED_OUT,
)
from ndr_agent.llm import ExtractionResult, LLMRateLimitError
from ndr_agent.storage import SQLiteAgentStore
from dellivery_tms.client import TMSClient
from dellivery_tms.models import NDRPage, WriteResult, WriteStatus


def _ok_write(key: str) -> WriteResult:
    return WriteResult(
        idempotency_key=key,
        action_fingerprint=f"fp-{key}",
        status=WriteStatus.CONFIRMED,
        http_status=200,
        data={"ok": True},
        attempts_count=1,
        replayed_from_cache=False,
    )


class _FakeTMS(TMSClient):
    def __init__(self) -> None:
        self.ndrs: dict[str, dict] = {}
        self.reattempt_calls: list[dict] = []
        self.rto_calls: list[dict] = []
        self.address_calls: list[dict] = []
        self.prepaid_calls: list[dict] = []
        self.opt_out_calls: list[dict] = []

    def list_ndr(self, *, page: int = 1, awb: str | None = None, api_key: str) -> NDRPage:
        items = [self.ndrs[awb]] if awb and awb in self.ndrs else []
        return NDRPage(items=items, page=page, per_page=20, next_page=None, raw={"items": items})

    def reattempt(self, awb: str, *, date: str, slot: str, attempt_no: int, api_key: str, **kwargs) -> WriteResult:
        self.reattempt_calls.append(
            {"awb": awb, "date": date, "slot": slot, "attempt_no": attempt_no}
        )
        return _ok_write(f"idem-{awb}")

    def mark_rto(self, awb: str, *, reason: str, attempt_no: int, api_key: str, **kwargs) -> WriteResult:
        self.rto_calls.append({"awb": awb, "reason": reason, "attempt_no": attempt_no})
        return _ok_write(f"idem-rto-{awb}")

    def update_address(
        self,
        awb: str,
        *,
        line1: str,
        landmark: str,
        city: str,
        pincode: str,
        attempt_no: int,
        api_key: str,
        **kwargs,
    ) -> WriteResult:
        self.address_calls.append({"awb": awb, "pincode": pincode})
        return _ok_write(f"idem-addr-{awb}")

    def switch_payment_mode(self, awb: str, *, mode: str, attempt_no: int, api_key: str, **kwargs) -> WriteResult:
        self.prepaid_calls.append({"awb": awb, "mode": mode})
        return _ok_write(f"idem-pay-{awb}")

    def opt_out(self, awb: str, *, attempt_no: int, api_key: str, **kwargs) -> WriteResult:
        self.opt_out_calls.append({"awb": awb, "attempt_no": attempt_no})
        return _ok_write(f"idem-stop-{awb}")


class _SlotAndConfirmLLM:
    def extract(self, masked_text: str, *, state: str, proposed_date: str | None = None, proposed_slot: str | None = None) -> ExtractionResult:
        return ExtractionResult(intent="provide_slot", day_offset=1, slot="evening")


class _DownLLM:
    def extract(self, masked_text: str, *, state: str, proposed_date: str | None = None, proposed_slot: str | None = None) -> ExtractionResult:
        raise LLMRateLimitError("429 quota exhausted")


class PostResolvedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        db_path = str(Path(self.tmp.name) / "test.db")
        self.store = SQLiteAgentStore(db_path)
        self.tms = _FakeTMS()
        self.now = datetime(2026, 12, 24, 5, 0, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _make_confirmed_conv(self, *, awb: str, lang: str, llm) -> tuple[ConversationEngine, str]:
        engine = ConversationEngine(
            tms_client=self.tms,
            store=self.store,
            llm=llm,
            now_fn=lambda: self.now,
        )
        self.tms.ndrs[awb] = {
            "awb": awb,
            "attempt_no": 1,
            "reason_code": "CUSTOMER_NOT_REACHABLE",
            "brand": "TestBrand",
            "customer": {"phone": f"+9198000{len(awb):05d}", "preferred_language": lang},
            "address": {"city": "Bengaluru", "pincode": "560001"},
        }
        started = engine.start_conversation(awb=awb, tms_api_key="test_key")
        cid = started["conversation_id"]
        # Confirm a re-attempt (using deterministic fallback / slot + clear yes)
        engine.handle_message(conversation_id=cid, text="tomorrow evening")
        engine.handle_message(conversation_id=cid, text="yes")
        conv = self.store.get_conversation(cid)
        assert conv is not None
        self.assertEqual(conv.state, STATE_CONFIRMED)
        return engine, cid

    def test_post_resolved_change_requests_all_four_languages_and_llm_down(self) -> None:
        cases = [
            # (lang, message)
            ("en", "need to cancel"),
            ("en", "please change date to Friday"),
            ("en", "change address"),
            ("en", "I won't be there"),
            ("hinglish", "order cancel kar do"),
            ("hinglish", "delivery time badal do"),
            ("hinglish", "naya address par bhejna hai"),
            ("hinglish", "kal ghar par nahi rahunga"),
            ("hi", "मुझे ऑर्डर रद्द करना है"),
            ("hi", "कृपया तारीख बदल दें"),
            ("hi", "पता बदलना है"),
            ("hi", "मैं कल घर पर नहीं रहूंगा"),
            ("ta", "ஆர்டரை ரத்து செய்ய வேண்டும்"),
            ("ta", "டெலிவரி நேரம் மாற்ற வேண்டும்"),
            ("ta", "முகவரி மாற்ற வேண்டும்"),
            ("ta", "நான் வீட்டில் இருக்க மாட்டேன்"),
        ]
        for idx, (lang, msg) in enumerate(cases):
            with self.subTest(lang=lang, msg=msg):
                awb = f"AWB_PR_{idx}"
                before_reattempt = len(self.tms.reattempt_calls)
                engine, cid = self._make_confirmed_conv(awb=awb, lang=lang, llm=_DownLLM())
                self.assertEqual(len(self.tms.reattempt_calls), before_reattempt + 1)

                res = engine.handle_message(conversation_id=cid, text=msg)
                reply = res["messages"][0]["text"]
                self.assertNotIn("already booked", reply.lower())
                self.assertNotIn("we'll see you then", reply.lower())

                # No additional TMS writes
                self.assertEqual(len(self.tms.reattempt_calls), before_reattempt + 1)
                self.assertEqual(len(self.tms.rto_calls), 0)
                self.assertEqual(len(self.tms.address_calls), 0)
                self.assertEqual(len(self.tms.prepaid_calls), 0)

                # Flagged for ops and visible under Needs attention
                conv = self.store.get_conversation(cid)
                assert conv is not None
                self.assertEqual(conv.state, STATE_NEEDS_OPS)
                self.assertTrue(conv.needs_ops)
                timeline = self.store.get_shipment_timeline(awb)
                self.assertIn("flagged_for_ops", [e.event_type for e in timeline])
                needs_attn = self.store.list_conversations(filter_mode="needs_attention", limit=50)
                self.assertIn(cid, [c.conversation_id for c in needs_attn])

    def test_plain_greetings_thanks_ok_and_dont_cancel_keep_current_reply(self) -> None:
        benign_messages = [
            ("en", "hi"),
            ("en", "thanks"),
            ("en", "ok"),
            ("en", "Don't cancel"),
            ("hinglish", "cancel mat karo"),
            ("hi", "रद्द मत करो"),
            ("ta", "ரத்து செய்ய வேண்டாம்"),
            ("hi", "धन्यवाद"),
            ("ta", "நன்றி"),
        ]
        for idx, (lang, msg) in enumerate(benign_messages):
            with self.subTest(lang=lang, msg=msg):
                awb = f"AWB_OK_{idx}"
                engine, cid = self._make_confirmed_conv(awb=awb, lang=lang, llm=_SlotAndConfirmLLM())
                res = engine.handle_message(conversation_id=cid, text=msg)
                reply = res["messages"][0]["text"]
                conv = self.store.get_conversation(cid)
                assert conv is not None
                self.assertEqual(conv.state, STATE_CONFIRMED)
                self.assertFalse(conv.needs_ops)
                self.assertTrue(
                    "already" in reply.lower()
                    or "pehle hi" in reply.lower()
                    or "पहले से ही" in reply
                    or "ஏற்கனவே" in reply
                )

    def test_stop_after_resolved_still_opts_out(self) -> None:
        engine, cid = self._make_confirmed_conv(awb="AWB_STOP_POST", lang="en", llm=_DownLLM())
        res = engine.handle_message(conversation_id=cid, text="STOP")
        reply = res["messages"][0]["text"]
        self.assertIn("opted out", reply.lower())
        conv = self.store.get_conversation(cid)
        assert conv is not None
        self.assertEqual(conv.state, STATE_OPTED_OUT)
        self.assertEqual(len(self.tms.opt_out_calls), 1)
        self.assertEqual(self.tms.opt_out_calls[0]["awb"], "AWB_STOP_POST")


if __name__ == "__main__":
    unittest.main()
