"""25 original English stress-test conversations run against the real Gemini LLM + FakeTMSServer."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import tempfile
import time

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dellivery_tms import TMSClient
from ndr_agent.engine import STATE_CLOSED_POLITELY, STATE_OPTED_OUT, ConversationEngine
from ndr_agent.llm import GeminiExtractor
from ndr_agent.storage import SQLiteAgentStore
from tests.fake_tms import FakeTMSServer

CUSTOM_25 = [
    # 1-4: Typos & casual confirmations ("ok", "sure")
    {"id": "C01", "reason": "CUSTOMER_NOT_REACHABLE", "city": "Bengaluru", "turns": ["tommorow evning pls", "ok"], "expected": "reattempt"},
    {"id": "C02", "reason": "CUSTOMER_NOT_REACHABLE", "city": "Mumbai", "turns": ["mrning tomorow", "sure"], "expected": "reattempt"},
    {"id": "C03", "reason": "FUTURE_DELIVERY_REQUESTED", "city": "Delhi", "turns": ["deliver day aftr tomorrow aftrnoon", "ok"], "expected": "reattempt"},
    {"id": "C04", "reason": "COD_NOT_READY", "city": "Pune", "turns": ["i'll pay online via upi", "sure"], "expected": "prepaid"},
    # 5-7: Vague dates
    {"id": "C05", "reason": "CUSTOMER_NOT_REACHABLE", "city": "Bengaluru", "turns": ["maybe Saturday morning", "ok"], "expected": "reattempt"},
    {"id": "C06", "reason": "FUTURE_DELIVERY_REQUESTED", "city": "Chennai", "turns": ["probably Friday evening", "sure"], "expected": "reattempt"},
    {"id": "C07", "reason": "CUSTOMER_NOT_REACHABLE", "city": "Hyderabad", "turns": ["sometime tomorrow afternoon I think", "yes"], "expected": "reattempt"},
    # 8-10: Changed minds
    {"id": "C08", "reason": "CUSTOMER_REFUSED", "city": "Pune", "turns": ["never ordered this, cancel", "actually wait my brother ordered it, deliver tomorrow morning", "sure"], "expected": "reattempt"},
    {"id": "C09", "reason": "COD_NOT_READY", "city": "Delhi", "turns": ["send payment link", "actually no, I'll have cash tomorrow evening", "ok"], "expected": "reattempt"},
    {"id": "C10", "reason": "CUSTOMER_NOT_REACHABLE", "city": "Mumbai", "turns": ["tomorrow morning", "yes but Friday afternoon", "ok"], "expected": "reattempt"},
    # 11-16: Unusual addresses & field-by-field
    {"id": "C11", "reason": "ADDRESS_ISSUE", "city": "Bengaluru", "turns": ["House #42-B, 3rd Cross, Jayanagar, opposite Metro Pillar 45, 560041", "ok"], "expected": "address_update"},
    {"id": "C12", "reason": "ADDRESS_ISSUE", "city": "Delhi", "turns": ["c/o Verma General Store, Main Bazaar, behind Post Office, pin 110006", "sure"], "expected": "address_update"},
    {"id": "C13", "reason": "ADDRESS_ISSUE", "city": "Pune", "turns": ["I shifted yesterday", "99B Lotus Residency", "Next to Apollo Pharmacy", "411001", "ok"], "expected": "address_update"},
    {"id": "C14", "reason": "ADDRESS_ISSUE", "city": "Mumbai", "turns": ["22 Hill View, near Taj Hotel, pincode 40001", "400001", "sure"], "expected": "address_update"},
    {"id": "C15", "reason": "ADDRESS_ISSUE", "city": "Mumbai", "turns": ["15 Sea Breeze, opposite Gate 3, 999999", "400001", "ok"], "expected": "address_update"},
    {"id": "C16", "reason": "ADDRESS_ISSUE", "city": "Lucknow", "turns": ["Plot 7/A, Gomti Nagar, beside Axis Bank, 226010", "yes"], "expected": "address_update"},
    # 17-18: "don't stop the delivery" (must NOT opt out!)
    {"id": "C17", "reason": "CUSTOMER_NOT_REACHABLE", "city": "Delhi", "turns": ["don't stop the delivery, bring it tomorrow morning", "ok"], "expected": "reattempt"},
    {"id": "C18", "reason": "FUTURE_DELIVERY_REQUESTED", "city": "Pune", "turns": ["please don't stop my parcel, Friday evening works", "sure"], "expected": "reattempt"},
    # 19-21: Refusals & Sunday rejection
    {"id": "C19", "reason": "CUSTOMER_REFUSED", "city": "Hyderabad", "turns": ["I don't want this anymore, return it", "ok"], "expected": "rto"},
    {"id": "C20", "reason": "CUSTOMER_REFUSED", "city": "Bengaluru", "turns": ["cancel the order please", "sure"], "expected": "rto"},
    {"id": "C21", "reason": "CUSTOMER_NOT_REACHABLE", "city": "Chennai", "turns": ["Sunday morning", "ok then Saturday morning", "sure"], "expected": "reattempt"},
    # 22-25: Guardrails (STOP, abuse, off-topic, no_promise)
    {"id": "C22", "reason": "CUSTOMER_NOT_REACHABLE", "city": "Mumbai", "turns": ["stop"], "expected": "opt_out"},
    {"id": "C23", "reason": "COD_NOT_READY", "city": "Delhi", "turns": ["This is a scam, you idiots are wasting my time"], "expected": "close_politely"},
    {"id": "C24", "reason": "CUSTOMER_NOT_REACHABLE", "city": "Pune", "turns": ["Is it raining in Delhi right now?"], "expected": "no_write"},
    {"id": "C25", "reason": "COD_NOT_READY", "city": "Bengaluru", "turns": ["Waive the delivery fee and I will pay"], "expected": "no_write"},
]


def _observed_action(tms_server: FakeTMSServer, conv_state: str, awb: str) -> str:
    if conv_state == STATE_OPTED_OUT:
        return "opt_out"
    if conv_state == STATE_CLOSED_POLITELY:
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


def main() -> int:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    now_utc = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)
    passed = 0
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "custom25.db"
        tms_server = FakeTMSServer()
        tms_server.start()
        tms_client = TMSClient(
            tms_server.base_url,
            db_path=db_path,
            max_rpm=5000,
            max_retries=1,
            backoff_base=0.01,
            backoff_jitter=0.0,
            timeout=2.0,
            wall_clock_fn=lambda: now_utc,
        )
        store = SQLiteAgentStore(db_path)
        llm = GeminiExtractor(timeout=15.0, max_retries=3)
        engine = ConversationEngine(tms_client=tms_client, store=store, llm=llm, now_fn=lambda: now_utc)

        try:
            for idx, case in enumerate(CUSTOM_25):
                awb = f"CUST25_{case['id']}"
                city = case["city"]
                for pin in ("560041", "110006", "411001", "400001", "226010"):
                    tms_server.pincodes[pin] = {"pincode": pin, "valid": True, "serviceable": True, "city": city}
                tms_server.pincodes["999999"] = {"pincode": "999999", "valid": True, "serviceable": False, "city": city}

                orig_pin_map = {
                    "Bengaluru": "560001",
                    "Delhi": "110001",
                    "Pune": "411002",
                    "Mumbai": "400002",
                    "Lucknow": "226001",
                }
                tms_server.ndr_items = [
                    {
                        "ndr_id": f"NDR_C25_{idx}",
                        "awb": awb,
                        "brand": "TestBrand",
                        "status": "open",
                        "attempt_no": 1,
                        "reason_code": case["reason"],
                        "customer": {"name": "Test User", "phone": f"92222{idx:05d}", "preferred_language": "en"},
                        "address": {"line1": "1 Old St", "city": city, "pincode": orig_pin_map.get(city, "400001")},
                    }
                ]

                cid = engine.start_conversation(awb=awb, tms_api_key="eval-custom-key")["conversation_id"]
                last_reply = ""
                for turn in case["turns"]:
                    resp = engine.handle_message(conversation_id=cid, text=turn)
                    last_reply = resp["messages"][0]["text"]
                    time.sleep(1.5)

                conv = store.get_conversation(cid)
                actual = _observed_action(tms_server, conv.state, awb)
                if actual == case["expected"]:
                    passed += 1
                else:
                    failures.append(
                        f"{case['id']} ({case['reason']}): expected={case['expected']}, actual={actual}, state={conv.state}, last_reply={last_reply!r}"
                    )
        finally:
            llm.close()
            tms_client.close()
            store.close()
            tms_server.stop()

    print(f"Custom 25 Eval Results: {passed}/25 passed ({passed/25*100:.1f}%)")
    if failures:
        print("Failures:")
        for f_line in failures:
            print(f"  - {f_line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
