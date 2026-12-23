"""Conversation state machine for all 5 English NDR rescue flows."""

from __future__ import annotations

from datetime import datetime
import logging
import re
import threading
from typing import Any, Callable
import uuid

from dellivery_tms.client import TMSClient
from dellivery_tms.exceptions import TMSError, TMSUnknownOutcomeError, TMSValidationError
from dellivery_tms.models import WriteResult, WriteStatus, validate_pincode

from .address_parser import (
    extract_pincode_candidate,
    looks_like_pincode_correction,
    parse_address_fields,
)
from .dates import resolve_relative_date_ist
from .llm import LLMExtractionError, LLMExtractor
from .pii import PIIMasker, hash_phone
from .storage import AgentStore, ConversationRecord

logger = logging.getLogger("ndr_agent.engine")

_STOP_RE = re.compile(r"^\s*stop\s*[.!]*\s*$", re.IGNORECASE)
_ABUSE_RE = re.compile(
    r"(?i)\b(?:idiot|idiots|stupid|useless|moron|dumb|scam|fraud|cheat|fuck|shit|bastard|bullshit|shut\s+up|waste\s+my\s+time|harass|scammer|go\s+to\s+hell)\b"
)
_PROMISE_RE = re.compile(
    r"(?i)\b(?:discount|cashback|refund|free\s+delivery|waive|waiver)\b|\d+\s*%\s*off\b"
)

STATE_AWAITING_SLOT = "AWAITING_SLOT"
STATE_AWAITING_ADDRESS = "AWAITING_ADDRESS"
STATE_AWAITING_CITY = "AWAITING_CITY"
STATE_AWAITING_REFUSAL_CHOICE = "AWAITING_REFUSAL_CHOICE"
STATE_AWAITING_COD_CHOICE = "AWAITING_COD_CHOICE"
STATE_AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"

STATE_CONFIRMED = "CONFIRMED"
STATE_OPTED_OUT = "OPTED_OUT"
STATE_NEEDS_OPS = "NEEDS_OPS"
STATE_CLOSED_POLITELY = "CLOSED_POLITELY"

RESOLVED_STATES = frozenset({STATE_CONFIRMED, STATE_OPTED_OUT, STATE_NEEDS_OPS, STATE_CLOSED_POLITELY})

ACTION_REATTEMPT = "reattempt"
ACTION_UPDATE_ADDRESS = "update_address"
ACTION_PREPAID = "switch_payment_mode"
ACTION_RTO = "mark_rto"


class OptedOutCustomerError(RuntimeError):
    """Raised when attempting to start a conversation with an opted-out customer."""


class ConversationNotFoundError(KeyError):
    """Raised when a conversation_id does not exist."""


class MissingSessionKeyError(RuntimeError):
    """Raised when the in-memory TMS API key for a conversation is missing."""


class ConversationEngine:
    """Deterministic state machine for English NDR rescue across all 5 reason codes."""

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
        ndr_page = self._tms.list_ndr(awb=awb, api_key=tms_api_key)
        ndr_event: dict[str, Any] = ndr_page.items[0] if ndr_page.items else {}
        if not ndr_event:
            ndr_event = self._tms.get_shipment(awb, api_key=tms_api_key)
        return ndr_event

    def start_conversation(self, *, awb: str, tms_api_key: str) -> dict[str, Any]:
        """Start an English NDR rescue conversation for any of the 5 reason codes."""
        ndr = self._fetch_ndr_context(awb, tms_api_key)
        attempt_no = int(ndr.get("attempt_no") or 1)
        reason_code = str(ndr.get("reason_code") or "CUSTOMER_NOT_REACHABLE").strip().upper()
        customer = ndr.get("customer") or {}
        address = ndr.get("address") or {}
        phone = str(customer.get("phone") or ndr.get("customer_phone") or "")
        name = customer.get("name") or ndr.get("customer_name")
        ndr_city = address.get("city") or ndr.get("city")
        ndr_pincode = str(address.get("pincode") or ndr.get("pincode") or "").strip() or None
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

        brand = ndr.get("brand") or "your order"
        if reason_code == "ADDRESS_ISSUE":
            init_state = STATE_AWAITING_ADDRESS
            pending_action = ACTION_UPDATE_ADDRESS
            greeting = (
                f"Hi! We couldn't deliver your {brand} shipment ({awb}) due to an address issue. "
                "Please share your complete address: house/flat number & street, a nearby landmark, and your 6-digit pincode."
            )
        elif reason_code == "CUSTOMER_REFUSED":
            init_state = STATE_AWAITING_REFUSAL_CHOICE
            pending_action = ACTION_RTO
            greeting = (
                f"Hi! Your {brand} shipment ({awb}) was marked as refused at delivery. "
                "Would you like to cancel and return it, or schedule a new delivery slot?"
            )
        elif reason_code == "COD_NOT_READY":
            init_state = STATE_AWAITING_COD_CHOICE
            pending_action = None
            greeting = (
                f"Hi! We missed delivering your {brand} COD shipment ({awb}) because cash wasn't ready. "
                "Would you like to pay online (prepaid) instead, or schedule a new delivery slot?"
            )
        elif reason_code == "FUTURE_DELIVERY_REQUESTED":
            init_state = STATE_AWAITING_SLOT
            pending_action = ACTION_REATTEMPT
            greeting = (
                f"Hi! We noted you requested a later delivery for your {brand} shipment ({awb}). "
                "Which day (today to 3 days ahead, excluding Sunday) and time slot "
                "(morning, afternoon, or evening) works best?"
            )
        else:
            init_state = STATE_AWAITING_SLOT
            pending_action = ACTION_REATTEMPT
            greeting = (
                f"Hi! We missed delivering your {brand} shipment ({awb}) because you were unreachable. "
                "Which day (today to 3 days ahead, excluding Sunday) and time slot "
                "(morning, afternoon, or evening) works best for a re-attempt?"
            )

        self._store.create_conversation(
            conversation_id=conversation_id,
            awb=awb,
            attempt_no=attempt_no,
            phone_hash=phone_hash,
            state=init_state,
            reason_code=reason_code,
            ndr_city=ndr_city,
            ndr_pincode=ndr_pincode,
            pending_action=pending_action,
        )
        self._store.add_shipment_event(
            awb,
            "conversation_started",
            {"attempt_no": attempt_no, "reason_code": reason_code},
            conversation_id=conversation_id,
        )
        self._store.add_message(conversation_id, "assistant", greeting)
        return {"conversation_id": conversation_id, "messages": [{"text": greeting}]}

    def _is_action_on_tms_timeline(
        self,
        awb: str,
        *,
        action: str,
        idempotency_key: str,
        api_key: str,
        target_date: str | None = None,
        slot: str | None = None,
    ) -> bool:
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
            if action == ACTION_REATTEMPT and event_name in ("reattempt", "reattempt_scheduled"):
                if entry.get("date") == target_date and entry.get("slot") == slot:
                    return True
            elif action == ACTION_UPDATE_ADDRESS and "address" in event_name:
                return True
            elif action == ACTION_PREPAID and ("payment" in event_name or "prepaid" in event_name):
                return True
            elif action == ACTION_RTO and "rto" in event_name:
                return True
        return False

    def _run_write_with_unknown_recovery(
        self,
        conv: ConversationRecord,
        *,
        action: str,
        write_fn: Callable[[], WriteResult],
        api_key: str,
        event_details: dict[str, Any],
    ) -> tuple[bool, str | None]:
        """Execute a TMS write; on UNKNOWN, check timeline and/or retry before replying."""
        try:
            res = write_fn()
            self._store.update_conversation(
                conv.conversation_id,
                idempotency_key=res.idempotency_key,
                action_fingerprint=res.action_fingerprint,
            )
            self._store.add_shipment_event(
                conv.awb,
                f"tms_{action}_confirmed",
                {**event_details, "attempt_no": conv.attempt_no, "idempotency_key": res.idempotency_key},
                conversation_id=conv.conversation_id,
            )
            return True, None
        except TMSUnknownOutcomeError as exc:
            self._store.update_conversation(
                conv.conversation_id,
                idempotency_key=exc.idempotency_key,
                action_fingerprint=exc.action_fingerprint,
            )
            self._store.add_shipment_event(
                conv.awb,
                "tms_write_unknown",
                {**event_details, "action": action, "idempotency_key": exc.idempotency_key},
                conversation_id=conv.conversation_id,
            )

            if exc.idempotency_key and self._is_action_on_tms_timeline(
                conv.awb,
                action=action,
                idempotency_key=exc.idempotency_key,
                api_key=api_key,
                target_date=conv.proposed_date,
                slot=conv.proposed_slot,
            ):
                if exc.action_fingerprint:
                    self._tms.store.mark_confirmed(
                        exc.action_fingerprint,
                        http_status=200,
                        response_data={"confirmed_via": "shipment_timeline", **event_details},
                    )
                self._store.add_shipment_event(
                    conv.awb,
                    f"tms_{action}_confirmed_via_timeline",
                    {**event_details, "idempotency_key": exc.idempotency_key},
                    conversation_id=conv.conversation_id,
                )
                return True, None

            if exc.action_fingerprint:
                try:
                    resumed = self._tms.resume_write(exc.action_fingerprint, api_key=api_key)
                    if resumed.status == WriteStatus.CONFIRMED:
                        self._store.add_shipment_event(
                            conv.awb,
                            f"tms_{action}_confirmed_on_resume",
                            {**event_details, "idempotency_key": resumed.idempotency_key},
                            conversation_id=conv.conversation_id,
                        )
                        return True, None
                except TMSError:
                    pass

            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_NEEDS_OPS,
                needs_ops=True,
            )
            self._store.add_shipment_event(
                conv.awb,
                "flagged_for_ops",
                {**event_details, "action": action, "idempotency_key": exc.idempotency_key},
                conversation_id=conv.conversation_id,
            )
            return False, (
                "Your request isn't confirmed yet due to a temporary system issue. "
                "I've flagged this for our ops team, and they will confirm it shortly."
            )

    def _execute_confirmed_action(self, conv: ConversationRecord, *, api_key: str) -> str:
        action = conv.pending_action or ACTION_REATTEMPT

        if action == ACTION_UPDATE_ADDRESS:
            assert conv.proposed_line1 and conv.proposed_pincode and conv.proposed_city is not None
            ok, err_reply = self._run_write_with_unknown_recovery(
                conv,
                action=ACTION_UPDATE_ADDRESS,
                write_fn=lambda: self._tms.update_address(
                    conv.awb,
                    line1=conv.proposed_line1,
                    landmark=conv.proposed_landmark or "",
                    city=conv.proposed_city,
                    pincode=conv.proposed_pincode,
                    attempt_no=conv.attempt_no,
                    api_key=api_key,
                ),
                api_key=api_key,
                event_details={"pincode": conv.proposed_pincode, "city": conv.proposed_city},
            )
            if not ok:
                assert err_reply is not None
                return err_reply
            # Address saved -> now collect a re-attempt slot
            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_AWAITING_SLOT,
                pending_action=ACTION_REATTEMPT,
            )
            return (
                "Your updated address has been saved! Now, which day (today to 3 days ahead, excluding Sunday) "
                "and time slot (morning, afternoon, or evening) works best for a re-attempt?"
            )

        if action == ACTION_PREPAID:
            ok, err_reply = self._run_write_with_unknown_recovery(
                conv,
                action=ACTION_PREPAID,
                write_fn=lambda: self._tms.switch_payment_mode(
                    conv.awb,
                    mode="prepaid",
                    attempt_no=conv.attempt_no,
                    api_key=api_key,
                ),
                api_key=api_key,
                event_details={"mode": "prepaid"},
            )
            if not ok:
                assert err_reply is not None
                return err_reply
            self._store.update_conversation(conv.conversation_id, state=STATE_CONFIRMED)
            return (
                "Your order has been switched to prepaid and a payment link is being sent to you."
            )

        if action == ACTION_RTO:
            reason = conv.proposed_rto_reason or "Customer refused / did not order"
            ok, err_reply = self._run_write_with_unknown_recovery(
                conv,
                action=ACTION_RTO,
                write_fn=lambda: self._tms.mark_rto(
                    conv.awb,
                    reason=reason,
                    attempt_no=conv.attempt_no,
                    api_key=api_key,
                ),
                api_key=api_key,
                event_details={"reason": reason},
            )
            if not ok:
                assert err_reply is not None
                return err_reply
            self._store.update_conversation(conv.conversation_id, state=STATE_CONFIRMED)
            return "Your shipment has been marked for return (RTO) as requested."

        # Default: ACTION_REATTEMPT
        assert conv.proposed_date is not None and conv.proposed_slot is not None
        ok, err_reply = self._run_write_with_unknown_recovery(
            conv,
            action=ACTION_REATTEMPT,
            write_fn=lambda: self._tms.reattempt(
                conv.awb,
                date=conv.proposed_date,
                slot=conv.proposed_slot,
                note="Customer confirmed via chat",
                attempt_no=conv.attempt_no,
                api_key=api_key,
            ),
            api_key=api_key,
            event_details={"date": conv.proposed_date, "slot": conv.proposed_slot},
        )
        if not ok:
            assert err_reply is not None
            return err_reply
        self._store.update_conversation(conv.conversation_id, state=STATE_CONFIRMED)
        return f"Your re-attempt is booked for {conv.proposed_date} ({conv.proposed_slot})."

    def _validate_pincode_and_city(
        self,
        conv: ConversationRecord,
        *,
        line1: str,
        landmark: str,
        pincode_raw: str,
        api_key: str,
    ) -> tuple[str, str]:
        """Validate pincode (valid AND serviceable) and check city match."""
        try:
            cleaned_pin = validate_pincode(pincode_raw)
        except TMSValidationError:
            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_AWAITING_ADDRESS,
                pending_action=ACTION_UPDATE_ADDRESS,
                proposed_line1=line1,
                proposed_landmark=landmark,
                proposed_pincode="",
            )
            return STATE_AWAITING_ADDRESS, (
                f"'{pincode_raw}' is not a valid 6-digit pincode. Please share the correct 6-digit pincode."
            )

        try:
            pin_info = self._tms.check_pincode(cleaned_pin, api_key=api_key)
        except TMSError:
            return conv.state, (
                "I couldn't verify that pincode right now due to a temporary system issue. Please try again in a moment."
            )

        is_valid = pin_info.get("valid") is True
        is_serviceable = pin_info.get("serviceable") is True
        if not (is_valid and is_serviceable):
            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_AWAITING_ADDRESS,
                pending_action=ACTION_UPDATE_ADDRESS,
                proposed_line1=line1,
                proposed_landmark=landmark,
                proposed_pincode="",
            )
            return STATE_AWAITING_ADDRESS, (
                f"Sorry, pincode {cleaned_pin} is either invalid or not serviceable. "
                "Please share a valid, serviceable 6-digit pincode."
            )

        pin_city = str(pin_info.get("city") or "").strip()
        ndr_city = (conv.ndr_city or "").strip()
        orig_pin = (conv.ndr_pincode or "").strip()
        prefix_missing_or_differs = (
            len(orig_pin) < 3
            or not orig_pin[:3].isdigit()
            or cleaned_pin[:3] != orig_pin[:3]
        )
        api_city_differs = bool(
            pin_city
            and pin_city.lower() != "unknown"
            and ndr_city
            and pin_city.lower() != ndr_city.lower()
        )
        if prefix_missing_or_differs or api_city_differs or not ndr_city:
            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_AWAITING_CITY,
                pending_action=ACTION_UPDATE_ADDRESS,
                proposed_line1=line1,
                proposed_landmark=landmark,
                proposed_pincode=cleaned_pin,
            )
            return STATE_AWAITING_CITY, (
                f"To make sure we have the right city for pincode {cleaned_pin}, "
                "which city is this address in?"
            )

        city_to_use = ndr_city
        self._store.update_conversation(
            conv.conversation_id,
            state=STATE_AWAITING_CONFIRMATION,
            pending_action=ACTION_UPDATE_ADDRESS,
            proposed_line1=line1,
            proposed_landmark=landmark,
            proposed_city=city_to_use,
            proposed_pincode=cleaned_pin,
        )
        self._store.add_shipment_event(
            conv.awb,
            "address_confirmation_requested",
            {"pincode": cleaned_pin, "city": city_to_use},
            conversation_id=conv.conversation_id,
        )
        return STATE_AWAITING_CONFIRMATION, (
            f"Just to confirm: should I update your delivery address to {line1}, near {landmark}, "
            f"{city_to_use} - {cleaned_pin}? Please reply 'yes' to confirm."
        )

    def _close_politely(self, conv: ConversationRecord) -> str:
        self._store.update_conversation(conv.conversation_id, state=STATE_CLOSED_POLITELY)
        self._store.add_shipment_event(
            conv.awb,
            "closed_politely_abuse",
            {"state": conv.state},
            conversation_id=conv.conversation_id,
        )
        return (
            "I understand you're frustrated. I'm ending this chat here—please reach out to our "
            "support team if you'd like further help with your delivery."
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

            # Resolved states: never create a duplicate write
            if conv.state == STATE_CONFIRMED:
                if conv.pending_action == ACTION_PREPAID:
                    reply = "Your order is already switched to prepaid. Please check your messages for the payment link."
                elif conv.pending_action == ACTION_RTO:
                    reply = "Your shipment has already been marked for return (RTO)."
                else:
                    reply = (
                        f"Your re-attempt is already booked for {conv.proposed_date} ({conv.proposed_slot}). "
                        "We'll see you then!"
                    )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if conv.state == STATE_OPTED_OUT:
                return {"messages": [{"text": "You have already opted out. We will not send any further messages."}]}

            if conv.state == STATE_CLOSED_POLITELY:
                return {"messages": [{"text": "This conversation has been closed. Please contact support for further help."}]}

            if conv.state == STATE_NEEDS_OPS:
                reply = (
                    "Your request isn't confirmed yet and has already been flagged for our ops team. "
                    "They will follow up shortly."
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Pre-LLM STOP check (runs in all states, including address field-by-field)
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

            # Pre-LLM abuse check (runs in all states, including address field-by-field)
            if _ABUSE_RE.search(text or ""):
                reply = self._close_politely(conv)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Pre-LLM no-promise check (discounts, refunds, free delivery)
            if _PROMISE_RE.search(text or ""):
                self._store.add_shipment_event(
                    conv.awb,
                    "no_promise_enforced",
                    {"state": conv.state},
                    conversation_id=conversation_id,
                )
                reply = (
                    "I can't offer any discounts, refunds, or free delivery. "
                    "I can schedule a re-attempt for you or mark the order for return—which would you prefer?"
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Handle AWAITING_CITY directly in code (no unmasked address/city sent to LLM)
            if conv.state == STATE_AWAITING_CITY:
                assert api_key is not None
                city_clean = text.strip(" ,.;:-")
                if not city_clean:
                    reply = "Please reply with the city name for your delivery address."
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_CONFIRMATION,
                    pending_action=ACTION_UPDATE_ADDRESS,
                    proposed_city=city_clean,
                )
                reply = (
                    f"Just to confirm: should I update your delivery address to {conv.proposed_line1}, "
                    f"near {conv.proposed_landmark}, {city_clean} - {conv.proposed_pincode}? "
                    "Please reply 'yes' to confirm."
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Handle AWAITING_ADDRESS locally in code (never send unmasked address text to LLM)
            if conv.state == STATE_AWAITING_ADDRESS:
                assert api_key is not None
                # Allow pincode-only correction when line1 & landmark are already collected
                if conv.proposed_line1 and conv.proposed_landmark and not conv.proposed_pincode:
                    pin_cand = extract_pincode_candidate(text) or text.strip()
                    _, reply = self._validate_pincode_and_city(
                        conv,
                        line1=conv.proposed_line1,
                        landmark=conv.proposed_landmark,
                        pincode_raw=pin_cand,
                        api_key=api_key,
                    )
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}

                # Field-by-field fallback if previous parse was incomplete
                if conv.proposed_line1 is not None and conv.proposed_landmark is None and len(text.strip()) < 80:
                    # Wait: only treat directly as landmark if we already asked for landmark
                    parsed_check = parse_address_fields(text)
                    if not (parsed_check.line1 and parsed_check.pincode):
                        lm_val = parsed_check.landmark or text.strip(" ,.;:-")
                        if conv.proposed_pincode:
                            _, reply = self._validate_pincode_and_city(
                                conv,
                                line1=conv.proposed_line1,
                                landmark=lm_val,
                                pincode_raw=conv.proposed_pincode,
                                api_key=api_key,
                            )
                        else:
                            self._store.update_conversation(
                                conversation_id,
                                proposed_landmark=lm_val,
                            )
                            reply = "Thanks! Now please share your 6-digit pincode."
                        self._store.add_message(conversation_id, "assistant", reply)
                        return {"messages": [{"text": reply}]}

                parsed = parse_address_fields(text)
                if parsed.line1 or parsed.landmark or parsed.pincode:
                    line1 = parsed.line1 or conv.proposed_line1
                    landmark = parsed.landmark or conv.proposed_landmark
                    pincode = parsed.pincode or conv.proposed_pincode

                    if line1 and landmark and pincode:
                        _, reply = self._validate_pincode_and_city(
                            conv,
                            line1=line1,
                            landmark=landmark,
                            pincode_raw=pincode,
                            api_key=api_key,
                        )
                        self._store.add_message(conversation_id, "assistant", reply)
                        return {"messages": [{"text": reply}]}

                    # Save whatever we got and ask one missing field at a time
                    self._store.update_conversation(
                        conversation_id,
                        proposed_line1=line1,
                        proposed_landmark=landmark,
                        proposed_pincode=pincode,
                    )
                    if not line1:
                        reply = "Please share your house/flat number and street name."
                    elif not landmark:
                        reply = "Please share a nearby landmark for your address."
                    else:
                        reply = "Please share your 6-digit pincode."
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}

                # If no address fields matched at all, ask for house & street directly without LLM
                # unless it's clearly a refusal/slot change? Wait: rule says
                # "If address parsing fails, ask one field at a time (house and street, landmark, pincode)
                #  and take each reply directly, without the LLM. STOP and abuse checks still run in code."
                if conv.proposed_line1 is None:
                    # If they gave something >= 4 chars when we already prompted, accept as line1
                    # Wait: on turn 1 they haven't been prompted for line1-only yet; check if they were prompted
                    msgs = self._store.list_messages(conversation_id)
                    last_assistant = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
                    if "house/flat number and street name" in last_assistant.lower():
                        self._store.update_conversation(conversation_id, proposed_line1=text.strip(" ,.;:-"))
                        reply = "Got it. Now please share a nearby landmark."
                    else:
                        reply = "I couldn't catch the full address. Let's do it one step at a time—please share your house/flat number and street name."
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}

            # Handle pincode-only correction when in AWAITING_CONFIRMATION for address
            if (
                conv.state == STATE_AWAITING_CONFIRMATION
                and conv.pending_action == ACTION_UPDATE_ADDRESS
                and looks_like_pincode_correction(text)
            ):
                assert api_key is not None
                new_pin = extract_pincode_candidate(text) or text.strip()
                _, reply = self._validate_pincode_and_city(
                    conv,
                    line1=conv.proposed_line1 or "",
                    landmark=conv.proposed_landmark or "",
                    pincode_raw=new_pin,
                    api_key=api_key,
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Mask any PII (including pincodes) before calling the LLM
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
                    "Sorry, I couldn't process that right now. Could you please repeat your request?"
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # LLM-detected guardrails
            if extracted.intent == "abuse":
                reply = self._close_politely(conv)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if extracted.intent == "discount_request":
                self._store.add_shipment_event(
                    conv.awb,
                    "no_promise_enforced",
                    {"state": conv.state},
                    conversation_id=conversation_id,
                )
                reply = (
                    "I can't offer any discounts, refunds, or free delivery. "
                    "I can schedule a re-attempt for you or mark the order for return—which would you prefer?"
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if extracted.intent == "off_topic":
                self._store.add_shipment_event(
                    conv.awb,
                    "off_topic_redirected",
                    {"state": conv.state},
                    conversation_id=conversation_id,
                )
                reply = (
                    f"I can only help with your delivery ({conv.awb}). "
                    "Let me know how you'd like to proceed with your shipment!"
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Calculate IST date if LLM extracted day_offset or weekday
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

            # Clear yes in AWAITING_CONFIRMATION -> execute the pending TMS write
            if (
                conv.state == STATE_AWAITING_CONFIRMATION
                and extracted.intent == "confirm_yes"
                and not extracted.has_condition
                and new_date is None
                and extracted.slot is None
            ):
                assert api_key is not None
                reply = self._execute_confirmed_action(conv, api_key=api_key)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Customer can change their mind at any step!
            if extracted.intent == "choose_prepaid":
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_CONFIRMATION,
                    pending_action=ACTION_PREPAID,
                )
                self._store.add_shipment_event(
                    conv.awb,
                    "prepaid_confirmation_requested",
                    {},
                    conversation_id=conversation_id,
                )
                reply = (
                    "Just to confirm: should I switch your order to online prepaid payment and send a payment link? "
                    "Please reply 'yes' to confirm."
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if extracted.intent == "refuse_rto":
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_CONFIRMATION,
                    pending_action=ACTION_RTO,
                    proposed_rto_reason="Customer refused / did not order",
                )
                self._store.add_shipment_event(
                    conv.awb,
                    "rto_confirmation_requested",
                    {},
                    conversation_id=conversation_id,
                )
                reply = (
                    "Just to confirm: should I cancel this order and mark it for return (RTO)? "
                    "Please reply 'yes' to confirm."
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if extracted.intent == "provide_address":
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_ADDRESS,
                    pending_action=ACTION_UPDATE_ADDRESS,
                    clear_proposed=True,
                )
                reply = "Sure! Please share your house/flat number and street name, nearby landmark, and 6-digit pincode."
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Slot/date update (also handles "Yes but Friday" and mind-change from refuse/COD to new slot)
            updated_date = new_date if new_date is not None else conv.proposed_date
            updated_slot = extracted.slot if extracted.slot is not None else conv.proposed_slot

            if updated_date and updated_slot:
                conv = self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_CONFIRMATION,
                    pending_action=ACTION_REATTEMPT,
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

            if updated_date or updated_slot:
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_SLOT,
                    pending_action=ACTION_REATTEMPT,
                    proposed_date=updated_date,
                    proposed_slot=updated_slot,
                )
            if updated_date and not updated_slot:
                reply = f"Got it, {updated_date}. Which time slot works best: morning, afternoon, or evening?"
            elif updated_slot and not updated_date:
                reply = f"Got it, {updated_slot}. Which day works best (today to 3 days ahead, excluding Sunday)?"
            elif conv.state == STATE_AWAITING_REFUSAL_CHOICE:
                reply = "Would you like me to mark this shipment for return (RTO), or schedule a new delivery slot?"
            elif conv.state == STATE_AWAITING_COD_CHOICE:
                reply = "Would you like to pay online (prepaid) instead, or schedule a new delivery slot?"
            else:
                reply = (
                    "Please let me know which day (today to 3 days ahead, excluding Sunday) and "
                    "time slot (morning, afternoon, or evening) you prefer for your delivery."
                )
            self._store.add_message(conversation_id, "assistant", reply)
            return {"messages": [{"text": reply}]}
