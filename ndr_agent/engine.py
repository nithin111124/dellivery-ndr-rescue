"""Conversation state machine for CUSTOMER_NOT_REACHABLE (English only)."""

from __future__ import annotations

from datetime import datetime
import logging
import re
import threading
from typing import Any, Callable
import uuid

from dellivery_tms.client import TMSClient
from dellivery_tms.exceptions import TMSError, TMSUnknownOutcomeError
from dellivery_tms.models import WriteStatus

from .dates import resolve_relative_date_ist
from .llm import LLMExtractionError, LLMExtractor
from .pii import PIIMasker, hash_phone
from .storage import AgentStore, ConversationRecord

logger = logging.getLogger("ndr_agent.engine")

_STOP_RE = re.compile(r"^\s*stop\s*[.!]*\s*$", re.IGNORECASE)

STATE_AWAITING_SLOT = "AWAITING_SLOT"
STATE_AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
STATE_CONFIRMED = "CONFIRMED"
STATE_OPTED_OUT = "OPTED_OUT"
STATE_NEEDS_OPS = "NEEDS_OPS"

RESOLVED_STATES = frozenset({STATE_CONFIRMED, STATE_OPTED_OUT, STATE_NEEDS_OPS})


class OptedOutCustomerError(RuntimeError):
    """Raised when attempting to start a conversation with an opted-out customer."""


class ConversationNotFoundError(KeyError):
    """Raised when a conversation_id does not exist."""


class MissingSessionKeyError(RuntimeError):
    """Raised when the in-memory TMS API key for a conversation is missing."""


class ConversationEngine:
    """Deterministic state machine for English CUSTOMER_NOT_REACHABLE NDR rescue."""

    def __init__(
        self,
        *,
        tms_client: TMSClient,
        store: AgentStore,
        llm: LLMExtractor,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._tms = tms_client
        self._store = store
        self._llm = llm
        self._now_fn = now_fn

        # Kept strictly in memory — never persisted to SQLite/Postgres or logged.
        self._api_keys: dict[str, str] = {}
        self._maskers: dict[str, PIIMasker] = {}
        self._global_lock = threading.Lock()
        self._conv_locks: dict[str, threading.Lock] = {}

    def _get_conv_lock(self, conversation_id: str) -> threading.Lock:
        with self._global_lock:
            lock = self._conv_locks.get(conversation_id)
            if lock is None:
                lock = threading.Lock()
                self._conv_locks[conversation_id] = lock
            return lock

    def _get_masker(self, conversation_id: str) -> PIIMasker:
        with self._global_lock:
            return self._maskers.get(conversation_id, PIIMasker())

    def _fetch_ndr_context(self, awb: str, tms_api_key: str) -> dict[str, Any]:
        """Fetch NDR event (and shipment fallback) to get attempt_no, reason, and customer info."""
        ndr_page = self._tms.list_ndr(awb=awb, api_key=tms_api_key)
        ndr_event: dict[str, Any] = ndr_page.items[0] if ndr_page.items else {}
        if not ndr_event:
            shipment = self._tms.get_shipment(awb, api_key=tms_api_key)
            ndr_event = shipment
        return ndr_event

    def start_conversation(self, *, awb: str, tms_api_key: str) -> dict[str, Any]:
        """Start an English CUSTOMER_NOT_REACHABLE conversation for an AWB."""
        ndr = self._fetch_ndr_context(awb, tms_api_key)
        attempt_no = int(ndr.get("attempt_no") or 1)
        customer = ndr.get("customer") or {}
        address = ndr.get("address") or {}
        phone = str(customer.get("phone") or ndr.get("customer_phone") or "")
        name = customer.get("name") or ndr.get("customer_name")
        phone_hash = hash_phone(phone) if phone else f"awb:{awb}"

        if self._store.is_phone_opted_out(phone_hash):
            self._store.add_shipment_event(
                awb,
                "conversation_blocked_opted_out",
                {"phone_hash": phone_hash, "attempt_no": attempt_no},
            )
            raise OptedOutCustomerError("Customer has opted out; cannot start conversation.")

        conversation_id = str(uuid.uuid4())
        masker = PIIMasker(
            name=name,
            phone=phone,
            address_parts=(
                address.get("line1"),
                address.get("landmark"),
                address.get("city"),
                address.get("pincode"),
            ),
        )
        with self._global_lock:
            self._api_keys[conversation_id] = tms_api_key
            self._maskers[conversation_id] = masker
            self._conv_locks[conversation_id] = threading.Lock()

        self._store.create_conversation(
            conversation_id=conversation_id,
            awb=awb,
            attempt_no=attempt_no,
            phone_hash=phone_hash,
            state=STATE_AWAITING_SLOT,
        )
        self._store.add_shipment_event(
            awb,
            "conversation_started",
            {"attempt_no": attempt_no, "reason_code": ndr.get("reason_code", "CUSTOMER_NOT_REACHABLE")},
            conversation_id=conversation_id,
        )

        brand = ndr.get("brand") or "your order"
        greeting = (
            f"Hi! We missed delivering your {brand} shipment ({awb}) because you were unreachable. "
            "Which day (today to 3 days ahead, excluding Sunday) and time slot "
            "(morning, afternoon, or evening) works best for a re-attempt?"
        )
        self._store.add_message(conversation_id, "assistant", greeting)
        return {"conversation_id": conversation_id, "messages": [{"text": greeting}]}

    def _is_reattempt_on_tms_timeline(
        self,
        awb: str,
        *,
        target_date: str,
        slot: str,
        idempotency_key: str,
        api_key: str,
    ) -> bool:
        """Check GET /v1/shipments/{awb} timeline to see if the reattempt already landed."""
        try:
            shipment = self._tms.get_shipment(awb, api_key=api_key)
        except TMSError:
            return False
        timeline = shipment.get("timeline") or []
        for entry in timeline:
            if not isinstance(entry, dict):
                continue
            if entry.get("idempotency_key") == idempotency_key:
                return True
            event_name = str(entry.get("event") or entry.get("type") or "").lower()
            if (
                event_name in ("reattempt", "reattempt_scheduled")
                and entry.get("date") == target_date
                and entry.get("slot") == slot
            ):
                return True
        return False

    def _execute_reattempt_and_confirm(
        self,
        conv: ConversationRecord,
        *,
        api_key: str,
    ) -> str:
        """Execute TMS reattempt; if UNKNOWN, verify timeline and/or retry before replying."""
        assert conv.proposed_date is not None and conv.proposed_slot is not None
        target_date = conv.proposed_date
        slot = conv.proposed_slot

        try:
            res = self._tms.reattempt(
                conv.awb,
                date=target_date,
                slot=slot,
                note="Customer confirmed via chat",
                attempt_no=conv.attempt_no,
                api_key=api_key,
            )
            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_CONFIRMED,
                idempotency_key=res.idempotency_key,
                action_fingerprint=res.action_fingerprint,
            )
            self._store.add_shipment_event(
                conv.awb,
                "tms_reattempt_confirmed",
                {
                    "date": target_date,
                    "slot": slot,
                    "attempt_no": conv.attempt_no,
                    "idempotency_key": res.idempotency_key,
                },
                conversation_id=conv.conversation_id,
            )
            return f"Your re-attempt is booked for {target_date} ({slot})."

        except TMSUnknownOutcomeError as exc:
            self._store.update_conversation(
                conv.conversation_id,
                idempotency_key=exc.idempotency_key,
                action_fingerprint=exc.action_fingerprint,
            )
            self._store.add_shipment_event(
                conv.awb,
                "tms_write_unknown",
                {"date": target_date, "slot": slot, "idempotency_key": exc.idempotency_key},
                conversation_id=conv.conversation_id,
            )

            # Step 1: Check the shipment timeline on TMS first
            if exc.idempotency_key and self._is_reattempt_on_tms_timeline(
                conv.awb,
                target_date=target_date,
                slot=slot,
                idempotency_key=exc.idempotency_key,
                api_key=api_key,
            ):
                if exc.action_fingerprint:
                    self._tms.store.mark_confirmed(
                        exc.action_fingerprint,
                        http_status=200,
                        response_data={"confirmed_via": "shipment_timeline", "date": target_date, "slot": slot},
                    )
                self._store.update_conversation(conv.conversation_id, state=STATE_CONFIRMED)
                self._store.add_shipment_event(
                    conv.awb,
                    "tms_reattempt_confirmed_via_timeline",
                    {"date": target_date, "slot": slot, "idempotency_key": exc.idempotency_key},
                    conversation_id=conv.conversation_id,
                )
                return f"Your re-attempt is booked for {target_date} ({slot})."

            # Step 2: Retry once with the exact same Idempotency-Key via resume_write
            if exc.action_fingerprint:
                try:
                    resumed = self._tms.resume_write(exc.action_fingerprint, api_key=api_key)
                    if resumed.status == WriteStatus.CONFIRMED:
                        self._store.update_conversation(conv.conversation_id, state=STATE_CONFIRMED)
                        self._store.add_shipment_event(
                            conv.awb,
                            "tms_reattempt_confirmed_on_resume",
                            {"date": target_date, "slot": slot, "idempotency_key": resumed.idempotency_key},
                            conversation_id=conv.conversation_id,
                        )
                        return f"Your re-attempt is booked for {target_date} ({slot})."
                except TMSError:
                    pass

            # Step 3: Still unknown — do NOT say booked; flag for ops team
            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_NEEDS_OPS,
                needs_ops=True,
            )
            self._store.add_shipment_event(
                conv.awb,
                "flagged_for_ops",
                {"date": target_date, "slot": slot, "idempotency_key": exc.idempotency_key},
                conversation_id=conv.conversation_id,
            )
            return (
                "Your delivery slot request isn't confirmed yet due to a temporary system issue. "
                "I've flagged this for our ops team, and they will confirm it shortly."
            )

    def handle_message(self, *, conversation_id: str, text: str) -> dict[str, Any]:
        """Process one customer message at a time for a conversation."""
        lock = self._get_conv_lock(conversation_id)
        with lock:
            conv = self._store.get_conversation(conversation_id)
            if conv is None:
                raise ConversationNotFoundError(f"Unknown conversation_id: {conversation_id}")

            with self._global_lock:
                api_key = self._api_keys.get(conversation_id)
            if not api_key and conv.state not in RESOLVED_STATES:
                raise MissingSessionKeyError(f"No in-memory TMS API key for conversation {conversation_id}")

            masker = self._get_masker(conversation_id)
            masked_text = masker.mask(text)
            self._store.add_message(conversation_id, "customer", masked_text)
            self._store.add_shipment_event(
                conv.awb,
                "customer_message",
                {"state": conv.state},
                conversation_id=conversation_id,
            )

            # Rule 8: Never create a duplicate write if already resolved
            if conv.state == STATE_CONFIRMED:
                reply = (
                    f"Your re-attempt is already booked for {conv.proposed_date} ({conv.proposed_slot}). "
                    "We'll see you then!"
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if conv.state == STATE_OPTED_OUT:
                reply = "You have already opted out. We will not send any further messages."
                return {"messages": [{"text": reply}]}

            if conv.state == STATE_NEEDS_OPS:
                reply = (
                    "Your request isn't confirmed yet and has already been flagged for our ops team. "
                    "They will follow up shortly."
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Rule 5: STOP is checked in code BEFORE the LLM
            if _STOP_RE.match(text or ""):
                assert api_key is not None
                self._tms.opt_out(conv.awb, attempt_no=conv.attempt_no, api_key=api_key)
                self._store.mark_phone_opted_out(conv.phone_hash, awb=conv.awb, reason="STOP")
                self._store.update_conversation(conversation_id, state=STATE_OPTED_OUT)
                self._store.add_shipment_event(
                    conv.awb,
                    "opted_out",
                    {"attempt_no": conv.attempt_no},
                    conversation_id=conversation_id,
                )
                reply = "You have been opted out and will not receive any more messages from us."
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Rule 4 & 6: Mask PII before LLM; if LLM fails or times out, do NOT write anything
            try:
                now_utc = self._now_fn() if self._now_fn else None
                logger.info("Extracting intent/date/slot for conversation=%s msg=%s", conversation_id, masked_text)
                extracted = self._llm.extract(
                    masked_text,
                    state=conv.state,
                    proposed_date=conv.proposed_date,
                    proposed_slot=conv.proposed_slot,
                )
            except LLMExtractionError:
                self._store.add_shipment_event(
                    conv.awb,
                    "llm_extraction_failed",
                    {"state": conv.state},
                    conversation_id=conversation_id,
                )
                reply = (
                    "Sorry, I couldn't process that right now. Could you please share your preferred "
                    "delivery day (today to 3 days ahead, no Sundays) and slot (morning, afternoon, or evening)?"
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Calculate actual IST date in code if LLM extracted day_offset or weekday
            new_date: str | None = None
            if extracted.day_offset is not None or extracted.weekday is not None:
                resolved_date, date_err = resolve_relative_date_ist(
                    day_offset=extracted.day_offset,
                    weekday=extracted.weekday,
                    now_utc=now_utc,
                )
                if date_err:
                    self._store.add_shipment_event(
                        conv.awb,
                        "invalid_date_requested",
                        {"error": date_err},
                        conversation_id=conversation_id,
                    )
                    self._store.add_message(conversation_id, "assistant", date_err)
                    return {"messages": [{"text": date_err}]}
                new_date = resolved_date

            # Rule 2 & 3: Clear yes in AWAITING_CONFIRMATION -> write to TMS
            if (
                conv.state == STATE_AWAITING_CONFIRMATION
                and extracted.intent == "confirm_yes"
                and not extracted.has_condition
                and new_date is None
                and extracted.slot is None
            ):
                assert api_key is not None
                reply = self._execute_reattempt_and_confirm(conv, api_key=api_key)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Handle "Yes but Friday" or slot/date updates
            updated_date = new_date if new_date is not None else conv.proposed_date
            updated_slot = extracted.slot if extracted.slot is not None else conv.proposed_slot

            if updated_date and updated_slot:
                conv = self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_CONFIRMATION,
                    proposed_date=updated_date,
                    proposed_slot=updated_slot,
                )
                self._store.add_shipment_event(
                    conv.awb,
                    "confirmation_requested",
                    {"date": updated_date, "slot": updated_slot},
                    conversation_id=conversation_id,
                )
                reply = (
                    f"Just to confirm: should I schedule your delivery for {updated_date} "
                    f"in the {updated_slot}? Please reply 'yes' to confirm."
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Partial info collected — ask for what's missing
            if updated_date or updated_slot:
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_SLOT,
                    proposed_date=updated_date,
                    proposed_slot=updated_slot,
                )
            if updated_date and not updated_slot:
                reply = (
                    f"Got it, {updated_date}. Which time slot works best: morning, afternoon, or evening?"
                )
            elif updated_slot and not updated_date:
                reply = (
                    f"Got it, {updated_slot}. Which day works best (today to 3 days ahead, excluding Sunday)?"
                )
            else:
                reply = (
                    "Please let me know which day (today to 3 days ahead, excluding Sunday) and "
                    "time slot (morning, afternoon, or evening) you prefer for your delivery."
                )
            self._store.add_message(conversation_id, "assistant", reply)
            return {"messages": [{"text": reply}]}
