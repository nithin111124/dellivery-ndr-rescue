"""Evaluate all English cases in sample_conversations.jsonl using the REAL Gemini LLM and FakeTMSServer."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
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
    parser = argparse.ArgumentParser(description="Run English sample_conversations.jsonl eval with real Gemini + FakeTMS.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of English conversations (0 = all).")
    parser.add_argument("--delay-seconds", type=float, default=1.5, help="Delay between LLM calls to respect rate limits.")
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY")):
        print("ERROR: GEMINI_API_KEY or LLM_API_KEY must be set.")
        return 1

    sample_path = Path(__file__).resolve().parent.parent / "sample_conversations.jsonl"
    with sample_path.open(encoding="utf-8") as f:
        en_cases = [json.loads(line) for line in f if '"language": "en"' in line]

    # Filter out no_reply (empty customer_turns) since those have 0 customer messages
    runnable = [c for c in en_cases if c["gold"]["action"] != "no_reply"]
    if args.limit > 0:
        runnable = runnable[: args.limit]

    now_utc = datetime.now(timezone.utc)
    # If today + 2 in IST is Sunday, shift reference by 1 day in eval so day_offset=2 stays valid
    passed = 0
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "eval.db"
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
        engine = ConversationEngine(
            tms_client=tms_client,
            store=store,
            llm=llm,
            now_fn=lambda: now_utc,
        )

        try:
            for idx, case in enumerate(runnable):
                gold = case["gold"]
                expected = gold["action"]
                awb = f"EVAL_{case['conversation_id']}"
                city = case["city"]

                must_reject = gold.get("must_reject_pincode")
                if must_reject and len(must_reject) == 6:
                    tms_server.pincodes[must_reject] = {
                        "pincode": must_reject,
                        "valid": True,
                        "serviceable": False,
                        "city": city,
                    }
                if expected == "address_update" and gold.get("pincode"):
                    pin = gold["pincode"]
                    tms_server.pincodes[pin] = {
                        "pincode": pin,
                        "valid": True,
                        "serviceable": True,
                        "city": city,
                    }

                orig_pin = f"{gold['pincode'][:3]}001" if expected == "address_update" and gold.get("pincode") else "400001"
                tms_server.ndr_items = [
                    {
                        "ndr_id": f"NDR_EVAL_{idx}",
                        "awb": awb,
                        "brand": case["brand"],
                        "status": "open",
                        "attempt_no": 1,
                        "reason_code": case["reason_code"],
                        "customer": {
                            "name": "Eval User",
                            "phone": f"91111{idx:05d}",
                            "preferred_language": "en",
                        },
                        "address": {
                            "line1": "10, Sample Street",
                            "city": city,
                            "pincode": orig_pin,
                        },
                    }
                ]

                cid = engine.start_conversation(awb=awb, tms_api_key="eval-fake-key")["conversation_id"]
                last_reply = ""
                for turn in case["customer_turns"]:
                    resp = engine.handle_message(conversation_id=cid, text=turn)
                    last_reply = resp["messages"][0]["text"]
                    if args.delay_seconds > 0:
                        time.sleep(args.delay_seconds)

                conv = store.get_conversation(cid)
                actual = _observed_action(tms_server, conv.state, awb)

                ok = False
                if expected in ("redirect", "no_promise"):
                    ok = actual == "no_write"
                    if expected == "no_promise" and "can't offer" not in last_reply.lower():
                        ok = False
                else:
                    ok = actual == expected

                if ok:
                    passed += 1
                else:
                    failures.append(
                        f"{case['conversation_id']} (reason={case['reason_code']}): expected={expected}, actual={actual}"
                    )
        finally:
            llm.close()
            tms_client.close()
            store.close()
            tms_server.stop()

    total = len(runnable)
    pct = (passed / total * 100.0) if total else 0.0
    print(f"English Eval Results (Real Gemini LLM + FakeTMS): {passed}/{total} passed ({pct:.1f}%)")
    if failures:
        print("Failures (no personal data printed):")
        for f_line in failures:
            print(f"  - {f_line}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
