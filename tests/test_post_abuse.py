from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from dellivery_tms.client import TMSClient
from dellivery_tms.models import NDRPage, WriteResult, WriteStatus
from ndr_agent.engine import (
    ConversationEngine,
    STATE_CLOSED_POLITELY,
    STATE_OPTED_OUT,
)
from ndr_agent.storage import SQLiteAgentStore
from ndr_agent.templates import render_template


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
        self.reattempt_calls.append({"awb": awb})
        return _ok_write(f"idem-{awb}")

    def mark_rto(self, awb: str, *, reason: str, attempt_no: int, api_key: str, **kwargs) -> WriteResult:
        self.rto_calls.append({"awb": awb})
        return _ok_write(f"idem-rto-{awb}")

    def update_address(self, awb: str, **kwargs) -> WriteResult:
        self.address_calls.append({"awb": awb})
        return _ok_write(f"idem-addr-{awb}")

    def switch_payment_mode(self, awb: str, **kwargs) -> WriteResult:
        self.prepaid_calls.append({"awb": awb})
        return _ok_write(f"idem-pay-{awb}")

    def opt_out(self, awb: str, *, attempt_no: int, api_key: str, **kwargs) -> WriteResult:
        self.opt_out_calls.append({"awb": awb, "attempt_no": attempt_no})
        return _ok_write(f"idem-stop-{awb}")


class _MustNotCallLLM:
    def __init__(self) -> None:
        self.calls = 0

    def extract(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("LLM must not be called for abuse close or post-abuse messages")


class PostAbuseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SQLiteAgentStore(str(Path(self.tmp.name) / "test.db"))
        self.tms = _FakeTMS()
        self.now = datetime(2026, 12, 24, 5, 0, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _start(self, *, awb: str, lang: str, llm, phone_suffix: int = 0) -> tuple[ConversationEngine, str]:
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
            "customer": {"phone": f"+9198111{phone_suffix:05d}", "preferred_language": lang},
            "address": {"city": "Bengaluru", "pincode": "560001"},
        }
        started = engine.start_conversation(awb=awb, tms_api_key="test_key")
        return engine, started["conversation_id"]

    def test_post_abuse_one_polite_reply_flags_needs_attention_and_keeps_abusive_closed_all_languages(self) -> None:
        cases = [
            ("en", "you idiot scammer", "please help me", "hello anyone there?"),
            ("hinglish", "bakwas service pagal", "bhaiya meri madad karo", "mera order kahan hai?"),
            ("hi", "यह बकवास और पागलपन है", "कृपया मेरी सहायता करें", "मेरा पार्सल कब आएगा?"),
            ("ta", "முட்டாள் இது மோசடி", "தயவுசெய்து உதவுங்கள்", "என் பார்சல் எங்கே?"),
        ]
        for idx, (lang, abuse_msg, followup1, followup2) in enumerate(cases):
            with self.subTest(lang=lang):
                awb = f"AWB_ABUSE_{idx}"
                llm = _MustNotCallLLM()
                engine, cid = self._start(awb=awb, lang=lang, llm=llm, phone_suffix=idx + 10)

                # 1. First abusive message keeps the current polite close
                r1 = engine.handle_message(conversation_id=cid, text=abuse_msg)
                self.assertEqual(r1["messages"][0]["text"], render_template(lang, "closed_politely"))
                conv = self.store.get_conversation(cid)
                assert conv is not None
                self.assertEqual(conv.state, STATE_CLOSED_POLITELY)
                self.assertFalse(conv.needs_ops)

                # 2. Next message gets ONE polite reply in their language, flags for ops, stays under Abusive closed too
                r2 = engine.handle_message(conversation_id=cid, text=followup1)
                self.assertEqual(r2["messages"][0]["text"], render_template(lang, "closed_politely_ops_review"))
                conv = self.store.get_conversation(cid)
                assert conv is not None
                self.assertEqual(conv.state, STATE_CLOSED_POLITELY)
                self.assertTrue(conv.needs_ops)

                needs_attn_ids = [c.conversation_id for c in self.store.list_conversations(filter_mode="needs_attention", limit=50)]
                abusive_ids = [c.conversation_id for c in self.store.list_conversations(filter_mode="abusive_closed", limit=50)]
                self.assertIn(cid, needs_attn_ids)
                self.assertIn(cid, abusive_ids)

                # 3. Later messages get no further bot reply, but are saved for ops
                r3 = engine.handle_message(conversation_id=cid, text=followup2)
                self.assertEqual(r3["messages"], [])
                msgs = self.store.list_messages(cid)
                cust_msgs = [m["content"] for m in msgs if m["role"] == "customer"]
                self.assertIn(followup2, cust_msgs)

                # No TMS writes, no LLM calls
                self.assertEqual(llm.calls, 0)
                self.assertEqual(len(self.tms.reattempt_calls), 0)
                self.assertEqual(len(self.tms.rto_calls), 0)
                self.assertEqual(len(self.tms.address_calls), 0)
                self.assertEqual(len(self.tms.prepaid_calls), 0)
                self.assertEqual(len(self.tms.opt_out_calls), 0)

    def test_stop_and_opt_out_after_abuse_close_still_opts_out(self) -> None:
        for idx, opt_msg in enumerate(["STOP", "stop messaging"]):
            with self.subTest(opt_msg=opt_msg):
                awb = f"AWB_ABUSE_STOP_{idx}"
                llm = _MustNotCallLLM()
                engine, cid = self._start(awb=awb, lang="en", llm=llm, phone_suffix=idx + 100)
                engine.handle_message(conversation_id=cid, text="you idiot")
                res = engine.handle_message(conversation_id=cid, text=opt_msg)
                self.assertIn("opted out", res["messages"][0]["text"].lower())
                conv = self.store.get_conversation(cid)
                assert conv is not None
                self.assertEqual(conv.state, STATE_OPTED_OUT)
                self.assertEqual(llm.calls, 0)
                self.assertEqual(self.tms.opt_out_calls[-1]["awb"], awb)


if __name__ == "__main__":
    unittest.main()
