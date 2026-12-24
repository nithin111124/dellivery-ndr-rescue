"""Automatic NDR outreach, 2-hour reminder, and ops handoff worker (no LLM calls)."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import threading
from typing import Any, Callable
import uuid

from dellivery_tms.client import TMSClient

from .engine import (
    ACTION_REATTEMPT,
    ACTION_RTO,
    ACTION_UPDATE_ADDRESS,
    RESOLVED_STATES,
    STATE_AWAITING_ADDRESS,
    STATE_AWAITING_COD_CHOICE,
    STATE_AWAITING_REFUSAL_CHOICE,
    STATE_AWAITING_SLOT,
)
from .i18n import normalize_preferred_language
from .pii import hash_phone
from .storage import AgentStore, ConversationRecord
from .templates import render_template
from .voice import TelnyxVoiceClient, TelnyxVoiceError, is_voice_enabled

logger = logging.getLogger("ndr_agent.outreach")


def is_auto_outreach_enabled() -> bool:
    val = os.environ.get("AUTO_OUTREACH", "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _initial_state_and_greeting(ndr: dict[str, Any]) -> tuple[str, str | None, str, str]:
    awb = str(ndr.get("awb") or "")
    reason_code = str(ndr.get("reason_code") or "CUSTOMER_NOT_REACHABLE").strip().upper()
    customer = ndr.get("customer") or {}
    lang = normalize_preferred_language(customer.get("preferred_language"))
    brand = ndr.get("brand") or "your order"

    if reason_code == "ADDRESS_ISSUE":
        init_state, pending_action, greet_key = STATE_AWAITING_ADDRESS, ACTION_UPDATE_ADDRESS, "greet_address"
    elif reason_code == "CUSTOMER_REFUSED":
        init_state, pending_action, greet_key = STATE_AWAITING_REFUSAL_CHOICE, ACTION_RTO, "greet_refused"
    elif reason_code == "COD_NOT_READY":
        init_state, pending_action, greet_key = STATE_AWAITING_COD_CHOICE, None, "greet_cod"
    elif reason_code == "FUTURE_DELIVERY_REQUESTED":
        init_state, pending_action, greet_key = STATE_AWAITING_SLOT, ACTION_REATTEMPT, "greet_future"
    else:
        init_state, pending_action, greet_key = STATE_AWAITING_SLOT, ACTION_REATTEMPT, "greet_unreachable"

    greeting = render_template(lang, greet_key, brand=brand, awb=awb)
    return init_state, pending_action, lang, greeting


def trigger_voice_reminder(
    *,
    store: AgentStore,
    voice_client: TelnyxVoiceClient,
    conv: ConversationRecord,
    now_iso: str,
) -> tuple[bool, str]:
    """Place at most one voice reminder call for (awb, attempt_no), respecting all skip rules."""
    if conv.state in RESOLVED_STATES:
        return False, "Conversation already resolved"
    if conv.human_takeover:
        return False, "Conversation taken over by ops"
    if store.is_phone_opted_out(conv.phone_hash):
        return False, "Customer opted out"
    if not voice_client.is_configured():
        return False, "Telnyx voice is not configured"
    if not store.claim_voice_call(
        awb=conv.awb,
        attempt_no=conv.attempt_no,
        conversation_id=conv.conversation_id,
        phone_hash=conv.phone_hash,
        now_iso=now_iso,
    ):
        return False, "Voice call already attempted for this shipment and attempt"
    try:
        res = voice_client.place_reminder_call(
            conversation_id=conv.conversation_id,
            awb=conv.awb,
            attempt_no=conv.attempt_no,
            language=conv.language,
        )
        store.add_shipment_event(
            conv.awb,
            "voice_call_initiated",
            {
                "attempt_no": conv.attempt_no,
                "language": conv.language,
                "call_control_id": res.get("call_control_id"),
            },
            conversation_id=conv.conversation_id,
        )
        return True, "initiated"
    except (TelnyxVoiceError, Exception) as exc:
        store.add_shipment_event(
            conv.awb,
            "voice_call_failed",
            {"attempt_no": conv.attempt_no, "error": type(exc).__name__},
            conversation_id=conv.conversation_id,
        )
        return False, f"Voice call failed: {type(exc).__name__}"


class OutreachWorker:
    """Polls open NDRs and runs 2h reminder + ops handoff without LLM calls."""

    def __init__(
        self,
        *,
        tms_client: TMSClient,
        store: AgentStore,
        api_key_fn: Callable[[], str | None] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        poll_interval_seconds: float | None = None,
        reminder_wait_seconds: float | None = None,
        ops_handoff_wait_seconds: float | None = None,
        max_new_per_cycle: int | None = None,
        reserve_for_live: int = 10,
        voice_client: TelnyxVoiceClient | None = None,
        voice_enabled: bool | None = None,
        voice_wait_seconds: float | None = None,
    ) -> None:
        self._tms = tms_client
        self._store = store
        self._api_key_fn = api_key_fn or (lambda: os.environ.get("TMS_API_KEY"))
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self.poll_interval_seconds = float(
            poll_interval_seconds
            if poll_interval_seconds is not None
            else os.environ.get("POLL_INTERVAL_SECONDS", "60")
        )
        self.reminder_wait_seconds = float(
            reminder_wait_seconds
            if reminder_wait_seconds is not None
            else os.environ.get("REMINDER_WAIT_SECONDS", "7200")
        )
        self.ops_handoff_wait_seconds = float(
            ops_handoff_wait_seconds
            if ops_handoff_wait_seconds is not None
            else os.environ.get("OPS_HANDOFF_WAIT_SECONDS", "7200")
        )
        self.max_new_per_cycle = int(
            max_new_per_cycle
            if max_new_per_cycle is not None
            else os.environ.get("MAX_NEW_PER_CYCLE", "20")
        )
        self.reserve_for_live = int(reserve_for_live)
        self._voice_client = voice_client
        self._voice_enabled = voice_enabled
        default_voice_wait = min(3600.0, self.ops_handoff_wait_seconds * 0.5)
        self.voice_wait_seconds = float(
            voice_wait_seconds
            if voice_wait_seconds is not None
            else os.environ.get("VOICE_WAIT_SECONDS", str(default_voice_wait))
        )

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self) -> dict[str, int]:
        """Run one safe outreach + reminder/handoff cycle (never raises)."""
        stats = {"started": 0, "reminded": 0, "voice_called": 0, "ops_flagged": 0, "skipped_budget": 0}
        now_dt = self._now_fn()
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        now_iso = now_dt.isoformat()

        # 1. Poll open NDRs (if TMS_API_KEY is configured and live-chat budget allows)
        raw_key = (self._api_key_fn() or "").strip()
        if raw_key:
            try:
                cursor = self._store.get_outreach_cursor()
                open_ndrs: list[dict[str, Any]] = []
                seen_pages: set[int] = set()

                if cursor.full_pass_done:
                    # After one full pass, check the last pages every cycle so new NDRs are reached quickly
                    page = max(1, cursor.last_total_pages - 1)
                    last_page_seen = cursor.last_total_pages
                    while not self._stop_event.is_set():
                        if not self._tms.has_background_budget(raw_key, reserve_for_live=self.reserve_for_live):
                            stats["skipped_budget"] += 1
                            break
                        res_page = self._tms.list_ndr(status="open", page=page, per_page=50, api_key=raw_key)
                        open_ndrs.extend(res_page.items)
                        last_page_seen = max(last_page_seen, page)
                        if res_page.next_page is None or res_page.next_page in seen_pages:
                            self._store.save_outreach_cursor(
                                next_page=1,
                                last_total_pages=last_page_seen,
                                full_pass_done=True,
                            )
                            break
                        seen_pages.add(page)
                        page = res_page.next_page
                else:
                    # Initial full pass: resume from saved page position and continue across cycles
                    page = max(1, cursor.next_page)
                    last_total = max(cursor.last_total_pages, page)
                    while not self._stop_event.is_set():
                        if not self._tms.has_background_budget(raw_key, reserve_for_live=self.reserve_for_live):
                            stats["skipped_budget"] += 1
                            self._store.save_outreach_cursor(
                                next_page=page,
                                last_total_pages=last_total,
                                full_pass_done=False,
                            )
                            break
                        res_page = self._tms.list_ndr(status="open", page=page, per_page=50, api_key=raw_key)
                        open_ndrs.extend(res_page.items)
                        last_total = max(last_total, page)
                        if res_page.next_page is None or res_page.next_page in seen_pages:
                            self._store.save_outreach_cursor(
                                next_page=1,
                                last_total_pages=last_total,
                                full_pass_done=True,
                            )
                            break
                        seen_pages.add(page)
                        page = res_page.next_page
                        self._store.save_outreach_cursor(
                            next_page=page,
                            last_total_pages=last_total,
                            full_pass_done=False,
                        )

                # Newest NDRs first so backlog doesn't starve fresh failures
                open_ndrs.sort(key=lambda item: str(item.get("attempted_at") or ""), reverse=True)

                for ndr in open_ndrs:
                    if self._stop_event.is_set() or stats["started"] >= self.max_new_per_cycle:
                        break
                    try:
                        awb = str(ndr.get("awb") or "").strip()
                        if not awb:
                            continue
                        attempt_no = int(ndr.get("attempt_no") or 1)
                        customer = ndr.get("customer") or {}
                        address = ndr.get("address") or {}
                        phone = str(customer.get("phone") or ndr.get("customer_phone") or "")
                        phone_hash = hash_phone(phone) if phone else f"awb:{awb}"
                        init_state, pending_action, lang, greeting = _initial_state_and_greeting(ndr)
                        job = self._store.claim_and_start_outreach(
                            awb=awb,
                            attempt_no=attempt_no,
                            conversation_id=str(uuid.uuid4()),
                            phone_hash=phone_hash,
                            state=init_state,
                            language=lang,
                            reason_code=str(ndr.get("reason_code") or "CUSTOMER_NOT_REACHABLE").strip().upper(),
                            ndr_city=address.get("city") or ndr.get("city"),
                            ndr_pincode=str(address.get("pincode") or ndr.get("pincode") or "").strip() or None,
                            ndr_attempted_at=str(ndr.get("attempted_at") or "").strip() or None,
                            pending_action=pending_action,
                            greeting=greeting,
                            now_iso=now_iso,
                        )
                        if job is not None:
                            stats["started"] += 1
                    except Exception as exc:
                        logger.warning("Outreach item failed safely: %s", type(exc).__name__)
            except Exception as exc:
                logger.warning("Outreach poll cycle failed safely: %s", type(exc).__name__)

        # 2. Process reminders & ops handoffs (no TMS calls, no LLM calls)
        try:
            active_jobs = self._store.list_active_outreach_jobs()
            for job, conv in active_jobs:
                if self._stop_event.is_set():
                    break
                try:
                    # Never remind or auto-flag opted-out, resolved, abusive-closed, or human-takeover chats
                    if conv.state in RESOLVED_STATES or conv.human_takeover or conv.needs_ops:
                        continue

                    if conv.last_customer_reply_at is None:
                        if job.status == "STARTED":
                            elapsed = (now_dt - _parse_iso(job.initial_sent_at)).total_seconds()
                            if elapsed >= self.reminder_wait_seconds:
                                reminder_text = render_template(conv.language, "reminder", awb=conv.awb)
                                self._store.mark_outreach_reminded(
                                    awb=job.awb,
                                    attempt_no=job.attempt_no,
                                    conversation_id=conv.conversation_id,
                                    reminder_text=reminder_text,
                                    now_iso=now_iso,
                                )
                                stats["reminded"] += 1
                        elif job.status == "REMINDED" and job.reminder_sent_at:
                            elapsed = (now_dt - _parse_iso(job.reminder_sent_at)).total_seconds()
                            if elapsed >= self.ops_handoff_wait_seconds:
                                self._store.mark_outreach_ops(
                                    awb=job.awb,
                                    attempt_no=job.attempt_no,
                                    conversation_id=conv.conversation_id,
                                    reason="no_reply_after_reminder",
                                    now_iso=now_iso,
                                )
                                stats["ops_flagged"] += 1
                            elif (
                                elapsed >= self.voice_wait_seconds
                                and job.voice_called_at is None
                                and (self._voice_enabled if self._voice_enabled is not None else is_voice_enabled())
                                and self._voice_client is not None
                            ):
                                ok, _ = trigger_voice_reminder(
                                    store=self._store,
                                    voice_client=self._voice_client,
                                    conv=conv,
                                    now_iso=now_iso,
                                )
                                if ok:
                                    stats["voice_called"] += 1
                    else:
                        # Customer replied and then went silent mid-conversation -> flag for ops after wait
                        last_act = _parse_iso(conv.last_customer_reply_at)
                        if (now_dt - last_act).total_seconds() >= self.ops_handoff_wait_seconds:
                            self._store.mark_outreach_ops(
                                awb=job.awb,
                                attempt_no=job.attempt_no,
                                conversation_id=conv.conversation_id,
                                reason="mid_conversation_silence",
                                now_iso=now_iso,
                            )
                            stats["ops_flagged"] += 1
                except Exception as exc:
                    logger.warning("Outreach followup check failed safely: %s", type(exc).__name__)
        except Exception as exc:
            logger.warning("Outreach followup listing failed safely: %s", type(exc).__name__)

        return stats

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception as exc:
                logger.warning("Outreach loop iteration error: %s", type(exc).__name__)
            self._stop_event.wait(self.poll_interval_seconds)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="outreach-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
