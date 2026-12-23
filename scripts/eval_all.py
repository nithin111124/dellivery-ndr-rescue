"""Evaluate sample_conversations.jsonl across en, hi, hinglish, ta with REAL Gemini LLM + FakeTMS."""

from __future__ import annotations

import argparse
from collections import defaultdict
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
    parser = argparse.ArgumentParser(description="Evaluate all 4 languages in sample_conversations.jsonl.")
    parser.add_argument("--per-lang", type=int, default=0, help="Samples per language (0 = all runnable samples).")
    parser.add_argument("--delay-seconds", type=float, default=1.5, help="Delay between turns to respect LLM rate limits.")
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY")):
        print("ERROR: GEMINI_API_KEY or LLM_API_KEY must be set.")
        return 1

    sample_path = Path(__file__).resolve().parent.parent / "sample_conversations.jsonl"
    with sample_path.open(encoding="utf-8") as f:
        all_cases = [json.loads(line) for line in f]

    runnable = [c for c in all_cases if c["gold"]["action"] != "no_reply"]
    if args.per_lang > 0:
        selected = []
        counts: dict[str, int] = defaultdict(int)
        for c in runnable:
            lang = c["language"]
            if counts[lang] < args.per_lang:
                selected.append(c)
                counts[lang] += 1
        runnable = selected

    now_utc = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)
    by_lang = defaultdict(lambda: [0, 0])  # [passed, total]
    by_outcome = defaultdict(lambda: [0, 0])
    rate_limit_failures: list[str] = []
    wrong_answer_failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "eval_all.db"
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
            for idx, case in enumerate(runnable):
                gold = case["gold"]
                expected = gold["action"]
                lang = case["language"]
                awb = f"EVALALL_{case['conversation_id']}"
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
                pref_lang = None if lang == "hinglish" else lang
                tms_server.ndr_items = [
                    {
                        "ndr_id": f"NDR_ALL_{idx}",
                        "awb": awb,
                        "brand": case["brand"],
                        "status": "open",
                        "attempt_no": 1,
                        "reason_code": case["reason_code"],
                        "customer": {
                            "name": "Eval User",
                            "phone": f"93333{idx:05d}",
                            "preferred_language": pref_lang,
                        },
                        "address": {
                            "line1": "10, Sample Street",
                            "city": city,
                            "pincode": orig_pin,
                        },
                    }
                ]

                cid = engine.start_conversation(awb=awb, tms_api_key="eval-all-key")["conversation_id"]
                last_reply = ""
                for turn in case["customer_turns"]:
                    resp = engine.handle_message(conversation_id=cid, text=turn)
                    last_reply = resp["messages"][0]["text"]
                    if args.delay_seconds > 0:
                        time.sleep(args.delay_seconds)

                conv = store.get_conversation(cid)
                actual = _observed_action(tms_server, conv.state, awb)
                events = store.get_shipment_timeline(awb)
                hit_rate_limit = any(e.event_type == "llm_rate_limit_error" for e in events)

                ok = False
                if expected in ("redirect", "no_promise"):
                    ok = actual == "no_write"
                else:
                    ok = actual == expected

                by_lang[lang][1] += 1
                by_outcome[expected][1] += 1
                if ok:
                    by_lang[lang][0] += 1
                    by_outcome[expected][0] += 1
                elif hit_rate_limit:
                    rate_limit_failures.append(
                        f"{case['conversation_id']} (lang={lang}, reason={case['reason_code']}, expected={expected})"
                    )
                else:
                    wrong_answer_failures.append(
                        f"{case['conversation_id']} (lang={lang}, reason={case['reason_code']}): expected={expected}, actual={actual}, state={conv.state}"
                    )
        finally:
            llm.close()
            tms_client.close()
            store.close()
            tms_server.stop()

    total_ok = sum(v[0] for v in by_lang.values())
    total_all = sum(v[1] for v in by_lang.values())
    print(f"Overall Accuracy: {total_ok}/{total_all} ({(total_ok / total_all * 100.0) if total_all else 0:.1f}%)")
    print("Accuracy by language:")
    for lang in ("en", "hi", "hinglish", "ta"):
        p, t = by_lang[lang]
        print(f"  {lang}: {p}/{t} ({(p / t * 100.0) if t else 0:.1f}%)")
    print("Accuracy by outcome:")
    for out_k in sorted(by_outcome):
        p, t = by_outcome[out_k]
        print(f"  {out_k}: {p}/{t} ({(p / t * 100.0) if t else 0:.1f}%)")
    print(f"LLM Quota / Rate-Limit Failures: {len(rate_limit_failures)}")
    for line in rate_limit_failures:
        print(f"  - {line}")
    print(f"Wrong-Answer Failures: {len(wrong_answer_failures)}")
    for line in wrong_answer_failures:
        print(f"  - {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
