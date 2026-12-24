"""Dual SQLite / Postgres persistence for conversations, opt-outs, and shipment timelines."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import sqlite3
import threading
from typing import Any, Callable, Protocol

from dellivery_tms.storage import _connect_postgres


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ConversationRecord:
    conversation_id: str
    awb: str
    attempt_no: int
    phone_hash: str
    state: str
    language: str = "en"
    reason_code: str = "CUSTOMER_NOT_REACHABLE"
    pending_action: str | None = None
    proposed_date: str | None = None
    proposed_slot: str | None = None
    proposed_line1: str | None = None
    proposed_landmark: str | None = None
    proposed_city: str | None = None
    proposed_pincode: str | None = None
    proposed_rto_reason: str | None = None
    ndr_city: str | None = None
    ndr_pincode: str | None = None
    ndr_attempted_at: str | None = None
    idempotency_key: str | None = None
    action_fingerprint: str | None = None
    needs_ops: bool = False
    human_takeover: bool = False
    last_customer_reply_at: str | None = None
    chat_token: str = ""
    started_by: str = "eval"
    brand: str = ""
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class OutreachJobRecord:
    awb: str
    attempt_no: int
    conversation_id: str | None
    phone_hash: str
    status: str
    initial_sent_at: str
    reminder_sent_at: str | None
    ops_flagged_at: str | None
    voice_called_at: str | None = None


@dataclass(frozen=True)
class OutreachCursorRecord:
    next_page: int
    last_total_pages: int
    full_pass_done: bool


@dataclass(frozen=True)
class ShipmentEventRecord:
    id: int
    awb: str
    conversation_id: str | None
    event_type: str
    details: dict[str, Any]
    created_at: str


class AgentStore(Protocol):
    def close(self) -> None: ...
    def is_phone_opted_out(self, phone_hash: str) -> bool: ...
    def mark_phone_opted_out(self, phone_hash: str, *, awb: str, reason: str = "STOP") -> None: ...
    def create_conversation(
        self,
        *,
        conversation_id: str,
        awb: str,
        attempt_no: int,
        phone_hash: str,
        state: str,
        language: str = "en",
        reason_code: str = "CUSTOMER_NOT_REACHABLE",
        ndr_city: str | None = None,
        ndr_pincode: str | None = None,
        ndr_attempted_at: str | None = None,
        pending_action: str | None = None,
        started_by: str = "eval",
        brand: str = "",
    ) -> ConversationRecord: ...
    def get_conversation(self, conversation_id: str) -> ConversationRecord | None: ...
    def get_conversation_by_token(self, chat_token: str) -> ConversationRecord | None: ...
    def get_latest_conversation_by_awb(self, awb: str) -> ConversationRecord | None: ...
    def list_conversations(
        self,
        *,
        filter_mode: str = "needs_attention",
        state: str | None = None,
        reason_code: str | None = None,
        language: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> list[ConversationRecord]: ...
    def get_ops_metrics(self) -> dict[str, Any]: ...
    def update_conversation(
        self,
        conversation_id: str,
        *,
        state: str | None = None,
        language: str | None = None,
        pending_action: str | None = None,
        proposed_date: str | None = None,
        proposed_slot: str | None = None,
        proposed_line1: str | None = None,
        proposed_landmark: str | None = None,
        proposed_city: str | None = None,
        proposed_pincode: str | None = None,
        proposed_rto_reason: str | None = None,
        idempotency_key: str | None = None,
        action_fingerprint: str | None = None,
        needs_ops: bool | None = None,
        human_takeover: bool | None = None,
        last_customer_reply_at: str | None = None,
        clear_proposed: bool = False,
    ) -> ConversationRecord: ...
    def add_message(self, conversation_id: str, role: str, content: str) -> None: ...
    def list_messages(self, conversation_id: str) -> list[dict[str, str]]: ...
    def add_shipment_event(
        self,
        awb: str,
        event_type: str,
        details: dict[str, Any] | None = None,
        *,
        conversation_id: str | None = None,
    ) -> ShipmentEventRecord: ...
    def get_shipment_timeline(self, awb: str) -> list[ShipmentEventRecord]: ...


_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS opted_out_phones (
    phone_hash TEXT PRIMARY KEY,
    awb        TEXT NOT NULL,
    reason     TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id     TEXT PRIMARY KEY,
    awb                 TEXT NOT NULL,
    attempt_no          INTEGER NOT NULL,
    phone_hash          TEXT NOT NULL,
    state               TEXT NOT NULL,
    language            TEXT NOT NULL DEFAULT 'en',
    reason_code         TEXT NOT NULL DEFAULT 'CUSTOMER_NOT_REACHABLE',
    pending_action      TEXT,
    proposed_date       TEXT,
    proposed_slot       TEXT,
    proposed_line1      TEXT,
    proposed_landmark   TEXT,
    proposed_city       TEXT,
    proposed_pincode    TEXT,
    proposed_rto_reason TEXT,
    ndr_city            TEXT,
    ndr_pincode         TEXT,
    ndr_attempted_at    TEXT,
    idempotency_key     TEXT,
    action_fingerprint  TEXT,
    needs_ops           INTEGER NOT NULL DEFAULT 0,
    human_takeover      INTEGER NOT NULL DEFAULT 0,
    last_customer_reply_at TEXT,
    chat_token          TEXT,
    started_by          TEXT NOT NULL DEFAULT 'eval',
    brand               TEXT NOT NULL DEFAULT '',
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outreach_jobs (
    awb              TEXT NOT NULL,
    attempt_no       INTEGER NOT NULL,
    conversation_id  TEXT,
    phone_hash       TEXT NOT NULL,
    status           TEXT NOT NULL,
    initial_sent_at  TEXT NOT NULL,
    reminder_sent_at TEXT,
    ops_flagged_at   TEXT,
    voice_called_at  TEXT,
    PRIMARY KEY (awb, attempt_no)
);

CREATE TABLE IF NOT EXISTS telnyx_webhook_events (
    dedup_key       TEXT PRIMARY KEY,
    event_type      TEXT NOT NULL,
    call_control_id TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_messages_cid ON conversation_messages(conversation_id, id);

CREATE TABLE IF NOT EXISTS shipment_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    awb             TEXT NOT NULL,
    conversation_id TEXT,
    event_type      TEXT NOT NULL,
    details_json    TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_shipment_events_awb ON shipment_events(awb, id);

CREATE TABLE IF NOT EXISTS outreach_cursor (
    id               INTEGER PRIMARY KEY,
    next_page        INTEGER NOT NULL DEFAULT 1,
    last_total_pages INTEGER NOT NULL DEFAULT 1,
    full_pass_done   INTEGER NOT NULL DEFAULT 0,
    updated_at       TEXT NOT NULL
);
"""

_PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS opted_out_phones (
    phone_hash TEXT PRIMARY KEY,
    awb        TEXT NOT NULL,
    reason     TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id     TEXT PRIMARY KEY,
    awb                 TEXT NOT NULL,
    attempt_no          INTEGER NOT NULL,
    phone_hash          TEXT NOT NULL,
    state               TEXT NOT NULL,
    language            TEXT NOT NULL DEFAULT 'en',
    reason_code         TEXT NOT NULL DEFAULT 'CUSTOMER_NOT_REACHABLE',
    pending_action      TEXT,
    proposed_date       TEXT,
    proposed_slot       TEXT,
    proposed_line1      TEXT,
    proposed_landmark   TEXT,
    proposed_city       TEXT,
    proposed_pincode    TEXT,
    proposed_rto_reason TEXT,
    ndr_city            TEXT,
    ndr_pincode         TEXT,
    ndr_attempted_at    TEXT,
    idempotency_key     TEXT,
    action_fingerprint  TEXT,
    needs_ops           BOOLEAN NOT NULL DEFAULT FALSE,
    human_takeover      BOOLEAN NOT NULL DEFAULT FALSE,
    last_customer_reply_at TEXT,
    chat_token          TEXT,
    started_by          TEXT NOT NULL DEFAULT 'eval',
    brand               TEXT NOT NULL DEFAULT '',
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outreach_jobs (
    awb              TEXT NOT NULL,
    attempt_no       INTEGER NOT NULL,
    conversation_id  TEXT,
    phone_hash       TEXT NOT NULL,
    status           TEXT NOT NULL,
    initial_sent_at  TEXT NOT NULL,
    reminder_sent_at TEXT,
    ops_flagged_at   TEXT,
    voice_called_at  TEXT,
    PRIMARY KEY (awb, attempt_no)
);

CREATE TABLE IF NOT EXISTS telnyx_webhook_events (
    dedup_key       TEXT PRIMARY KEY,
    event_type      TEXT NOT NULL,
    call_control_id TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_messages (
    id              SERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_messages_cid ON conversation_messages(conversation_id, id);

CREATE TABLE IF NOT EXISTS shipment_events (
    id              SERIAL PRIMARY KEY,
    awb             TEXT NOT NULL,
    conversation_id TEXT,
    event_type      TEXT NOT NULL,
    details_json    TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_shipment_events_awb ON shipment_events(awb, id);

CREATE TABLE IF NOT EXISTS outreach_cursor (
    id               INTEGER PRIMARY KEY,
    next_page        INTEGER NOT NULL DEFAULT 1,
    last_total_pages INTEGER NOT NULL DEFAULT 1,
    full_pass_done   BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at       TEXT NOT NULL
);
"""


def _row_to_conv(row: Any) -> ConversationRecord:
    return ConversationRecord(
        conversation_id=row["conversation_id"],
        awb=row["awb"],
        attempt_no=int(row["attempt_no"]),
        phone_hash=row["phone_hash"],
        state=row["state"],
        language=row["language"],
        reason_code=row["reason_code"],
        pending_action=row["pending_action"],
        proposed_date=row["proposed_date"],
        proposed_slot=row["proposed_slot"],
        proposed_line1=row["proposed_line1"],
        proposed_landmark=row["proposed_landmark"],
        proposed_city=row["proposed_city"],
        proposed_pincode=row["proposed_pincode"],
        proposed_rto_reason=row["proposed_rto_reason"],
        ndr_city=row["ndr_city"],
        ndr_pincode=row["ndr_pincode"],
        ndr_attempted_at=row["ndr_attempted_at"] if "ndr_attempted_at" in row.keys() else None,
        idempotency_key=row["idempotency_key"],
        action_fingerprint=row["action_fingerprint"],
        needs_ops=bool(row["needs_ops"]),
        human_takeover=bool(row["human_takeover"]),
        last_customer_reply_at=row["last_customer_reply_at"],
        chat_token=row["chat_token"] or "",
        started_by=row["started_by"] or "eval",
        brand=(row["brand"] or "") if "brand" in row.keys() else "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_outreach(row: Any) -> OutreachJobRecord:
    keys = row.keys() if hasattr(row, "keys") else ()
    return OutreachJobRecord(
        awb=row["awb"],
        attempt_no=int(row["attempt_no"]),
        conversation_id=row["conversation_id"],
        phone_hash=row["phone_hash"],
        status=row["status"],
        initial_sent_at=row["initial_sent_at"],
        reminder_sent_at=row["reminder_sent_at"],
        ops_flagged_at=row["ops_flagged_at"],
        voice_called_at=row["voice_called_at"] if "voice_called_at" in keys else None,
    )


def _row_to_event(row: Any) -> ShipmentEventRecord:
    return ShipmentEventRecord(
        id=int(row["id"]),
        awb=row["awb"],
        conversation_id=row["conversation_id"],
        event_type=row["event_type"],
        details=json.loads(row["details_json"]) if row["details_json"] else {},
        created_at=row["created_at"],
    )


_REATTEMPT_CONFIRMED_EVENTS = frozenset(
    {"tms_reattempt_confirmed", "tms_reattempt_confirmed_via_timeline", "tms_reattempt_confirmed_on_resume"}
)
_CONFIRMED_OUTCOME_EVENTS = _REATTEMPT_CONFIRMED_EVENTS | frozenset(
    {
        "tms_update_address_confirmed",
        "tms_update_address_confirmed_via_timeline",
        "tms_update_address_confirmed_on_resume",
        "tms_switch_payment_mode_confirmed",
        "tms_switch_payment_mode_confirmed_via_timeline",
        "tms_switch_payment_mode_confirmed_on_resume",
        "tms_mark_rto_confirmed",
        "tms_mark_rto_confirmed_via_timeline",
        "tms_mark_rto_confirmed_on_resume",
    }
)
_RESOLVED_TIMELINE_EVENTS = _CONFIRMED_OUTCOME_EVENTS | frozenset({"opted_out"})


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _compute_ops_metrics(
    conversations: list[ConversationRecord],
    events: list[ShipmentEventRecord],
) -> dict[str, Any]:
    """Compute per-(awb, attempt_no) metrics strictly from timeline events and conversation metadata."""
    from .llm import estimate_gemini_cost_inr

    conv_by_id: dict[str, ConversationRecord] = {c.conversation_id: c for c in conversations}
    contacted_keys: set[tuple[str, int]] = set()
    resolved_at_by_key: dict[tuple[str, int], datetime] = {}
    start_at_by_key: dict[tuple[str, int], datetime] = {}
    reattempt_keys: set[tuple[str, int]] = set()
    needs_ops_keys: set[tuple[str, int]] = set()
    abusive_closed_keys: set[tuple[str, int]] = set()

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    total_ai_cost_inr = 0.0

    for conv in conversations:
        key = (conv.awb, conv.attempt_no)
        start_dt = _parse_iso_dt(conv.ndr_attempted_at) or _parse_iso_dt(conv.created_at)
        if start_dt is not None and key not in start_at_by_key:
            start_at_by_key[key] = start_dt

    for ev in events:
        conv = conv_by_id.get(ev.conversation_id) if ev.conversation_id else None
        if conv is not None:
            key = (conv.awb, conv.attempt_no)
        else:
            attempt = ev.details.get("attempt_no")
            try:
                attempt_no = int(attempt) if attempt is not None else 1
            except (TypeError, ValueError):
                attempt_no = 1
            key = (ev.awb, attempt_no)

        ev_dt = _parse_iso_dt(ev.created_at)
        if ev.event_type == "conversation_started":
            contacted_keys.add(key)
        elif ev.event_type in _RESOLVED_TIMELINE_EVENTS:
            contacted_keys.add(key)
            if ev.event_type in _REATTEMPT_CONFIRMED_EVENTS:
                reattempt_keys.add(key)
            if ev_dt is not None and key not in resolved_at_by_key:
                resolved_at_by_key[key] = ev_dt
        elif ev.event_type == "flagged_for_ops":
            contacted_keys.add(key)
            needs_ops_keys.add(key)
        elif ev.event_type == "closed_politely_abuse":
            contacted_keys.add(key)
            abusive_closed_keys.add(key)
        elif ev.event_type == "llm_usage":
            pt = int(ev.details.get("prompt_tokens") or 0)
            ct = int(ev.details.get("completion_tokens") or 0)
            tt = int(ev.details.get("total_tokens") or (pt + ct))
            prompt_tokens += pt
            completion_tokens += ct
            total_tokens += tt
            total_ai_cost_inr += estimate_gemini_cost_inr(str(ev.details.get("model") or ""), pt, ct)

    resolved_keys = set(resolved_at_by_key.keys())
    needs_ops_only = needs_ops_keys - resolved_keys
    abusive_only = abusive_closed_keys - resolved_keys

    durations_sec: list[float] = []
    for key, res_dt in resolved_at_by_key.items():
        start_dt = start_at_by_key.get(key)
        if start_dt is not None:
            diff = (res_dt - start_dt).total_seconds()
            if diff >= 0:
                durations_sec.append(diff)
    durations_sec.sort()
    median_resolve_seconds: float | None = None
    if durations_sec:
        mid = len(durations_sec) // 2
        if len(durations_sec) % 2 == 1:
            median_resolve_seconds = durations_sec[mid]
        else:
            median_resolve_seconds = (durations_sec[mid - 1] + durations_sec[mid]) / 2.0

    reattempt_count = len(reattempt_keys)
    contacted_count = len(contacted_keys)
    reattempt_scheduled_pct = round((reattempt_count / contacted_count) * 100.0, 1) if contacted_count > 0 else 0.0
    ai_cost_per_reattempt_inr: float | None = (
        (total_ai_cost_inr / reattempt_count) if reattempt_count > 0 else None
    )

    return {
        "contacted": contacted_count,
        "resolved": len(resolved_keys),
        "reattempt_scheduled": reattempt_count,
        "reattempt_scheduled_pct": reattempt_scheduled_pct,
        "reattempt_scheduled_pct_label": f"{reattempt_scheduled_pct:.1f}%",
        "needs_ops": len(needs_ops_only),
        "abusive_closed": len(abusive_only),
        "rescued": 0,
        "rescued_pct_label": "Not available from sandbox",
        "delivery_status_label": "Not available from sandbox",
        "median_resolve_seconds": median_resolve_seconds,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "total_ai_cost_inr_estimate": round(total_ai_cost_inr, 4),
        "cost_per_rescue_label": "Not enough data",
        "ai_cost_per_reattempt_inr_estimate": (
            round(ai_cost_per_reattempt_inr, 4) if ai_cost_per_reattempt_inr is not None else None
        ),
    }


class SQLiteAgentStore:
    """Thread-safe SQLite store for conversations, opt-outs, and shipment timelines."""

    def __init__(self, db_path: str | Path = "dellivery_tms.db") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self._db_path,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SQLITE_SCHEMA)
            existing_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(conversations)").fetchall()}
            for col_name, col_def in (
                ("language", "TEXT NOT NULL DEFAULT 'en'"),
                ("reason_code", "TEXT NOT NULL DEFAULT 'CUSTOMER_NOT_REACHABLE'"),
                ("pending_action", "TEXT"),
                ("proposed_line1", "TEXT"),
                ("proposed_landmark", "TEXT"),
                ("proposed_city", "TEXT"),
                ("proposed_pincode", "TEXT"),
                ("proposed_rto_reason", "TEXT"),
                ("ndr_city", "TEXT"),
                ("ndr_pincode", "TEXT"),
                ("ndr_attempted_at", "TEXT"),
                ("human_takeover", "BOOLEAN NOT NULL DEFAULT FALSE"),
                ("last_customer_reply_at", "TEXT"),
                ("chat_token", "TEXT"),
                ("started_by", "TEXT NOT NULL DEFAULT 'eval'"),
                ("brand", "TEXT NOT NULL DEFAULT ''"),
            ):
                if col_name not in existing_cols:
                    self._conn.execute(f"ALTER TABLE conversations ADD COLUMN {col_name} {col_def}")
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_conversations_chat_token ON conversations(chat_token)"
            )
            job_cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(outreach_jobs)").fetchall()}
            if "voice_called_at" not in job_cols:
                self._conn.execute("ALTER TABLE outreach_jobs ADD COLUMN voice_called_at TEXT")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _run_immediate(self, fn):
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                res = fn()
                self._conn.execute("COMMIT")
                return res
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def is_phone_opted_out(self, phone_hash: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM opted_out_phones WHERE phone_hash = ?",
                (phone_hash,),
            ).fetchone()
            return row is not None

    def mark_phone_opted_out(self, phone_hash: str, *, awb: str, reason: str = "STOP") -> None:
        def _tx():
            now = _utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO opted_out_phones (phone_hash, awb, reason, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(phone_hash) DO NOTHING
                """,
                (phone_hash, awb, reason, now),
            )

        self._run_immediate(_tx)

    def create_conversation(
        self,
        *,
        conversation_id: str,
        awb: str,
        attempt_no: int,
        phone_hash: str,
        state: str,
        language: str = "en",
        reason_code: str = "CUSTOMER_NOT_REACHABLE",
        ndr_city: str | None = None,
        ndr_pincode: str | None = None,
        ndr_attempted_at: str | None = None,
        pending_action: str | None = None,
        started_by: str = "eval",
        brand: str = "",
    ) -> ConversationRecord:
        def _tx() -> ConversationRecord:
            now = _utc_now_iso()
            token = secrets.token_urlsafe(32)
            self._conn.execute(
                """
                INSERT INTO conversations (
                    conversation_id, awb, attempt_no, phone_hash, state, language, reason_code,
                    pending_action, proposed_date, proposed_slot, proposed_line1,
                    proposed_landmark, proposed_city, proposed_pincode, proposed_rto_reason,
                    ndr_city, ndr_pincode, ndr_attempted_at, idempotency_key, action_fingerprint, needs_ops,
                    chat_token, started_by, brand, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL, ?, ?, ?, NULL, NULL, 0, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    awb,
                    int(attempt_no),
                    phone_hash,
                    state,
                    language,
                    reason_code,
                    pending_action,
                    ndr_city,
                    ndr_pincode,
                    ndr_attempted_at,
                    token,
                    started_by,
                    brand,
                    now,
                    now,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return _row_to_conv(row)

        return self._run_immediate(_tx)

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return _row_to_conv(row) if row is not None else None

    def get_conversation_by_token(self, chat_token: str) -> ConversationRecord | None:
        if not chat_token or not chat_token.strip():
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE chat_token = ?",
                (chat_token,),
            ).fetchone()
            return _row_to_conv(row) if row is not None else None

    def get_latest_conversation_by_awb(self, awb: str) -> ConversationRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE awb = ? ORDER BY created_at DESC LIMIT 1",
                (awb,),
            ).fetchone()
            return _row_to_conv(row) if row is not None else None

    def update_conversation(
        self,
        conversation_id: str,
        *,
        state: str | None = None,
        language: str | None = None,
        pending_action: str | None = None,
        proposed_date: str | None = None,
        proposed_slot: str | None = None,
        proposed_line1: str | None = None,
        proposed_landmark: str | None = None,
        proposed_city: str | None = None,
        proposed_pincode: str | None = None,
        proposed_rto_reason: str | None = None,
        idempotency_key: str | None = None,
        action_fingerprint: str | None = None,
        needs_ops: bool | None = None,
        human_takeover: bool | None = None,
        last_customer_reply_at: str | None = None,
        clear_proposed: bool = False,
    ) -> ConversationRecord:
        def _tx() -> ConversationRecord:
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Conversation not found: {conversation_id}")
            cur_rec = _row_to_conv(row)
            new_state = state if state is not None else cur_rec.state
            new_lang = language if language is not None else cur_rec.language
            new_action = pending_action if pending_action is not None else cur_rec.pending_action
            new_date = None if clear_proposed else (proposed_date if proposed_date is not None else cur_rec.proposed_date)
            new_slot = None if clear_proposed else (proposed_slot if proposed_slot is not None else cur_rec.proposed_slot)
            new_line1 = None if clear_proposed else (proposed_line1 if proposed_line1 is not None else cur_rec.proposed_line1)
            new_lm = None if clear_proposed else (proposed_landmark if proposed_landmark is not None else cur_rec.proposed_landmark)
            new_city = None if clear_proposed else (proposed_city if proposed_city is not None else cur_rec.proposed_city)
            new_pin = None if clear_proposed else (proposed_pincode if proposed_pincode is not None else cur_rec.proposed_pincode)
            new_rto = None if clear_proposed else (proposed_rto_reason if proposed_rto_reason is not None else cur_rec.proposed_rto_reason)
            new_idem = idempotency_key if idempotency_key is not None else cur_rec.idempotency_key
            new_fp = action_fingerprint if action_fingerprint is not None else cur_rec.action_fingerprint
            new_ops = int(needs_ops) if needs_ops is not None else int(cur_rec.needs_ops)
            new_takeover = int(human_takeover) if human_takeover is not None else int(cur_rec.human_takeover)
            new_reply_at = last_customer_reply_at if last_customer_reply_at is not None else cur_rec.last_customer_reply_at
            now = _utc_now_iso()
            self._conn.execute(
                """
                UPDATE conversations
                SET state = ?, language = ?, pending_action = ?, proposed_date = ?, proposed_slot = ?,
                    proposed_line1 = ?, proposed_landmark = ?, proposed_city = ?,
                    proposed_pincode = ?, proposed_rto_reason = ?,
                    idempotency_key = ?, action_fingerprint = ?, needs_ops = ?,
                    human_takeover = ?, last_customer_reply_at = ?, updated_at = ?
                WHERE conversation_id = ?
                """,
                (
                    new_state,
                    new_lang,
                    new_action,
                    new_date,
                    new_slot,
                    new_line1,
                    new_lm,
                    new_city,
                    new_pin,
                    new_rto,
                    new_idem,
                    new_fp,
                    new_ops,
                    new_takeover,
                    new_reply_at,
                    now,
                    conversation_id,
                ),
            )
            updated = self._conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return _row_to_conv(updated)

        return self._run_immediate(_tx)

    def add_message(self, conversation_id: str, role: str, content: str) -> None:
        def _tx():
            now = _utc_now_iso()
            self._conn.execute(
                "INSERT INTO conversation_messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (conversation_id, role, content, now),
            )

        self._run_immediate(_tx)

    def list_messages(self, conversation_id: str) -> list[dict[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content, created_at FROM conversation_messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
            return [{"role": r["role"], "content": r["content"], "created_at": r["created_at"]} for r in rows]

    def add_shipment_event(
        self,
        awb: str,
        event_type: str,
        details: dict[str, Any] | None = None,
        *,
        conversation_id: str | None = None,
    ) -> ShipmentEventRecord:
        serialized = json.dumps(details or {}, separators=(",", ":"), ensure_ascii=False)

        def _tx() -> ShipmentEventRecord:
            now = _utc_now_iso()
            cur = self._conn.execute(
                """
                INSERT INTO shipment_events (awb, conversation_id, event_type, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (awb, conversation_id, event_type, serialized, now),
            )
            row = self._conn.execute(
                "SELECT * FROM shipment_events WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return _row_to_event(row)

        return self._run_immediate(_tx)

    def get_shipment_timeline(self, awb: str) -> list[ShipmentEventRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM shipment_events WHERE awb = ? ORDER BY id ASC",
                (awb,),
            ).fetchall()
            return [_row_to_event(r) for r in rows]

    def claim_and_start_outreach(
        self,
        *,
        awb: str,
        attempt_no: int,
        conversation_id: str,
        phone_hash: str,
        state: str,
        language: str,
        reason_code: str,
        ndr_city: str | None,
        ndr_pincode: str | None,
        ndr_attempted_at: str | None = None,
        pending_action: str | None,
        greeting: str,
        now_iso: str,
        brand: str = "",
    ) -> OutreachJobRecord | None:
        """Atomically claim (awb, attempt_no) and create conversation + greeting, or skip if opted-out/claimed."""

        def _tx() -> OutreachJobRecord | None:
            existing = self._conn.execute(
                "SELECT * FROM outreach_jobs WHERE awb = ? AND attempt_no = ?",
                (awb, int(attempt_no)),
            ).fetchone()
            if existing is not None:
                return None

            opted = self._conn.execute(
                "SELECT 1 FROM opted_out_phones WHERE phone_hash = ?",
                (phone_hash,),
            ).fetchone()
            if opted is not None:
                self._conn.execute(
                    """
                    INSERT INTO outreach_jobs (
                        awb, attempt_no, conversation_id, phone_hash, status,
                        initial_sent_at, reminder_sent_at, ops_flagged_at
                    ) VALUES (?, ?, NULL, ?, 'OPTED_OUT_SKIPPED', ?, NULL, NULL)
                    """,
                    (awb, int(attempt_no), phone_hash, now_iso),
                )
                details = json.dumps({"phone_hash": phone_hash, "attempt_no": int(attempt_no)}, separators=(",", ":"))
                self._conn.execute(
                    "INSERT INTO shipment_events (awb, conversation_id, event_type, details_json, created_at) VALUES (?, NULL, 'conversation_blocked_opted_out', ?, ?)",
                    (awb, details, now_iso),
                )
                return None

            token = secrets.token_urlsafe(32)
            self._conn.execute(
                """
                INSERT INTO conversations (
                    conversation_id, awb, attempt_no, phone_hash, state, language, reason_code,
                    pending_action, proposed_date, proposed_slot, proposed_line1,
                    proposed_landmark, proposed_city, proposed_pincode, proposed_rto_reason,
                    ndr_city, ndr_pincode, ndr_attempted_at, idempotency_key, action_fingerprint, needs_ops,
                    human_takeover, last_customer_reply_at, chat_token, started_by, brand, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL, ?, ?, ?, NULL, NULL, 0, 0, NULL, ?, 'outreach', ?, ?, ?)
                """,
                (
                    conversation_id,
                    awb,
                    int(attempt_no),
                    phone_hash,
                    state,
                    language,
                    reason_code,
                    pending_action,
                    ndr_city,
                    ndr_pincode,
                    ndr_attempted_at,
                    token,
                    brand,
                    now_iso,
                    now_iso,
                ),
            )
            self._conn.execute(
                "INSERT INTO conversation_messages (conversation_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
                (conversation_id, greeting, now_iso),
            )
            details = json.dumps(
                {"attempt_no": int(attempt_no), "reason_code": reason_code, "language": language, "auto_outreach": True},
                separators=(",", ":"),
            )
            self._conn.execute(
                "INSERT INTO shipment_events (awb, conversation_id, event_type, details_json, created_at) VALUES (?, ?, 'conversation_started', ?, ?)",
                (awb, conversation_id, details, now_iso),
            )
            self._conn.execute(
                """
                INSERT INTO outreach_jobs (
                    awb, attempt_no, conversation_id, phone_hash, status,
                    initial_sent_at, reminder_sent_at, ops_flagged_at
                ) VALUES (?, ?, ?, ?, 'STARTED', ?, NULL, NULL)
                """,
                (awb, int(attempt_no), conversation_id, phone_hash, now_iso),
            )
            row = self._conn.execute(
                "SELECT * FROM outreach_jobs WHERE awb = ? AND attempt_no = ?",
                (awb, int(attempt_no)),
            ).fetchone()
            return _row_to_outreach(row)

        return self._run_immediate(_tx)

    def list_active_outreach_jobs(self) -> list[tuple[OutreachJobRecord, ConversationRecord]]:
        """List outreach jobs in STARTED or REMINDED state paired with their conversation."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT j.*, c.state AS c_state, c.language AS c_language, c.reason_code AS c_reason_code,
                       c.pending_action AS c_pending_action, c.proposed_date AS c_proposed_date,
                       c.proposed_slot AS c_proposed_slot, c.proposed_line1 AS c_proposed_line1,
                       c.proposed_landmark AS c_proposed_landmark, c.proposed_city AS c_proposed_city,
                       c.proposed_pincode AS c_proposed_pincode, c.proposed_rto_reason AS c_proposed_rto_reason,
                       c.ndr_city AS c_ndr_city, c.ndr_pincode AS c_ndr_pincode,
                       c.idempotency_key AS c_idempotency_key, c.action_fingerprint AS c_action_fingerprint,
                       c.needs_ops AS c_needs_ops, c.human_takeover AS c_human_takeover,
                       c.last_customer_reply_at AS c_last_customer_reply_at,
                       c.brand AS c_brand, c.created_at AS c_created_at, c.updated_at AS c_updated_at
                FROM outreach_jobs j
                JOIN conversations c ON j.conversation_id = c.conversation_id
                WHERE j.status IN ('STARTED', 'REMINDED')
                ORDER BY j.initial_sent_at ASC
                """
            ).fetchall()
            out: list[tuple[OutreachJobRecord, ConversationRecord]] = []
            for r in rows:
                job = _row_to_outreach(r)
                conv = ConversationRecord(
                    conversation_id=r["conversation_id"],
                    awb=r["awb"],
                    attempt_no=int(r["attempt_no"]),
                    phone_hash=r["phone_hash"],
                    state=r["c_state"],
                    language=r["c_language"],
                    reason_code=r["c_reason_code"],
                    pending_action=r["c_pending_action"],
                    proposed_date=r["c_proposed_date"],
                    proposed_slot=r["c_proposed_slot"],
                    proposed_line1=r["c_proposed_line1"],
                    proposed_landmark=r["c_proposed_landmark"],
                    proposed_city=r["c_proposed_city"],
                    proposed_pincode=r["c_proposed_pincode"],
                    proposed_rto_reason=r["c_proposed_rto_reason"],
                    ndr_city=r["c_ndr_city"],
                    ndr_pincode=r["c_ndr_pincode"],
                    idempotency_key=r["c_idempotency_key"],
                    action_fingerprint=r["c_action_fingerprint"],
                    needs_ops=bool(r["c_needs_ops"]),
                    human_takeover=bool(r["c_human_takeover"]),
                    last_customer_reply_at=r["c_last_customer_reply_at"],
                    brand=r["c_brand"] or "",
                    created_at=r["c_created_at"],
                    updated_at=r["c_updated_at"],
                )
                out.append((job, conv))
            return out

    def mark_outreach_reminded(
        self,
        *,
        awb: str,
        attempt_no: int,
        conversation_id: str,
        reminder_text: str,
        now_iso: str,
    ) -> None:
        def _tx() -> None:
            self._conn.execute(
                "UPDATE outreach_jobs SET status = 'REMINDED', reminder_sent_at = ? WHERE awb = ? AND attempt_no = ? AND status = 'STARTED'",
                (now_iso, awb, int(attempt_no)),
            )
            self._conn.execute(
                "INSERT INTO conversation_messages (conversation_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
                (conversation_id, reminder_text, now_iso),
            )
            self._conn.execute(
                "INSERT INTO shipment_events (awb, conversation_id, event_type, details_json, created_at) VALUES (?, ?, 'reminder_sent', '{}', ?)",
                (awb, conversation_id, now_iso),
            )

        self._run_immediate(_tx)

    def mark_outreach_ops(
        self,
        *,
        awb: str,
        attempt_no: int,
        conversation_id: str,
        reason: str,
        now_iso: str,
    ) -> None:
        def _tx() -> None:
            self._conn.execute(
                "UPDATE outreach_jobs SET status = 'NEEDS_OPS', ops_flagged_at = ? WHERE awb = ? AND attempt_no = ?",
                (now_iso, awb, int(attempt_no)),
            )
            self._conn.execute(
                "UPDATE conversations SET state = 'NEEDS_OPS', needs_ops = 1, updated_at = ? WHERE conversation_id = ?",
                (now_iso, conversation_id),
            )
            details = json.dumps({"reason": reason}, separators=(",", ":"))
            self._conn.execute(
                "INSERT INTO shipment_events (awb, conversation_id, event_type, details_json, created_at) VALUES (?, ?, 'flagged_for_ops', ?, ?)",
                (awb, conversation_id, details, now_iso),
            )

        self._run_immediate(_tx)

    def get_outreach_cursor(self) -> OutreachCursorRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM outreach_cursor WHERE id = 1").fetchone()
            if row is None:
                return OutreachCursorRecord(next_page=1, last_total_pages=1, full_pass_done=False)
            return OutreachCursorRecord(
                next_page=int(row["next_page"]),
                last_total_pages=int(row["last_total_pages"]),
                full_pass_done=bool(row["full_pass_done"]),
            )

    def save_outreach_cursor(
        self,
        *,
        next_page: int,
        last_total_pages: int,
        full_pass_done: bool,
    ) -> None:
        def _tx() -> None:
            now = _utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO outreach_cursor (id, next_page, last_total_pages, full_pass_done, updated_at)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    next_page = excluded.next_page,
                    last_total_pages = excluded.last_total_pages,
                    full_pass_done = excluded.full_pass_done,
                    updated_at = excluded.updated_at
                """,
                (int(next_page), int(last_total_pages), int(full_pass_done), now),
            )

        self._run_immediate(_tx)

    def claim_voice_call(
        self,
        *,
        awb: str,
        attempt_no: int,
        conversation_id: str,
        phone_hash: str,
        now_iso: str,
    ) -> bool:
        """Atomically claim one voice call per (awb, attempt_no); returns False if already called."""

        def _tx() -> bool:
            row = self._conn.execute(
                "SELECT voice_called_at FROM outreach_jobs WHERE awb = ? AND attempt_no = ?",
                (awb, int(attempt_no)),
            ).fetchone()
            if row is not None:
                if row["voice_called_at"] is not None:
                    return False
                self._conn.execute(
                    "UPDATE outreach_jobs SET voice_called_at = ? WHERE awb = ? AND attempt_no = ?",
                    (now_iso, awb, int(attempt_no)),
                )
                return True
            self._conn.execute(
                """
                INSERT INTO outreach_jobs (
                    awb, attempt_no, conversation_id, phone_hash, status,
                    initial_sent_at, reminder_sent_at, ops_flagged_at, voice_called_at
                ) VALUES (?, ?, ?, ?, 'REMINDED', ?, ?, NULL, ?)
                """,
                (awb, int(attempt_no), conversation_id, phone_hash, now_iso, now_iso, now_iso),
            )
            return True

        return self._run_immediate(_tx)

    def claim_telnyx_webhook_event(
        self,
        *,
        event_id: str | None,
        call_control_id: str | None,
        event_type: str,
    ) -> bool:
        """Claim a Telnyx webhook event atomically; returns False if duplicate."""
        keys: list[str] = []
        if event_id and event_id.strip():
            keys.append(f"id:{event_id.strip()}")
        if call_control_id and call_control_id.strip():
            keys.append(f"cc:{call_control_id.strip()}:{event_type.strip()}")
        if not keys:
            return True

        def _tx() -> bool:
            now = _utc_now_iso()
            for k in keys:
                if (
                    self._conn.execute(
                        "SELECT 1 FROM telnyx_webhook_events WHERE dedup_key = ?",
                        (k,),
                    ).fetchone()
                    is not None
                ):
                    return False
            for k in keys:
                self._conn.execute(
                    "INSERT INTO telnyx_webhook_events (dedup_key, event_type, call_control_id, created_at) VALUES (?, ?, ?, ?)",
                    (k, event_type, call_control_id, now),
                )
            return True

        return self._run_immediate(_tx)

    def list_conversations(
        self,
        *,
        filter_mode: str = "needs_attention",
        state: str | None = None,
        reason_code: str | None = None,
        language: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> list[ConversationRecord]:
        where_sql, params = _build_conversation_where(
            "?",
            bool_true="1",
            filter_mode=filter_mode,
            state=state,
            reason_code=reason_code,
            language=language,
            search=search,
        )
        sql = f"SELECT * FROM conversations {where_sql} ORDER BY updated_at DESC LIMIT ?"
        params.append(max(1, min(int(limit), 500)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            return [_row_to_conv(r) for r in rows]

    def get_ops_metrics(self) -> dict[str, Any]:
        with self._lock:
            conv_rows = self._conn.execute("SELECT * FROM conversations").fetchall()
            ev_rows = self._conn.execute("SELECT * FROM shipment_events ORDER BY id ASC").fetchall()
        convs = [_row_to_conv(r) for r in conv_rows]
        events = [_row_to_event(r) for r in ev_rows]
        return _compute_ops_metrics(convs, events)


def _build_conversation_where(
    ph: str,
    *,
    bool_true: str,
    filter_mode: str,
    state: str | None,
    reason_code: str | None,
    language: str | None,
    search: str | None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    mode = (filter_mode or "needs_attention").strip().lower()
    if mode == "needs_attention":
        clauses.append(f"(needs_ops = {bool_true} OR human_takeover = {bool_true} OR state = 'NEEDS_OPS')")
    elif mode == "resolved":
        clauses.append("state IN ('CONFIRMED', 'OPTED_OUT')")
    elif mode == "active":
        clauses.append("state NOT IN ('CONFIRMED', 'OPTED_OUT', 'NEEDS_OPS', 'CLOSED_POLITELY')")
    elif mode == "abusive_closed":
        clauses.append("state = 'CLOSED_POLITELY'")

    if state and state.strip():
        clauses.append(f"state = {ph}")
        params.append(state.strip().upper())
    if reason_code and reason_code.strip():
        clauses.append(f"reason_code = {ph}")
        params.append(reason_code.strip().upper())
    if language and language.strip():
        clauses.append(f"language = {ph}")
        params.append(language.strip().lower())
    if search and search.strip():
        q = f"%{search.strip().lower()}%"
        clauses.append(f"(LOWER(awb) LIKE {ph} OR LOWER(conversation_id) LIKE {ph})")
        params.extend([q, q])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


class PostgresAgentStore:
    """Thread-safe Postgres store for conversations, opt-outs, and shipment timelines."""

    def __init__(
        self,
        database_url: str,
        *,
        connect_fn: Callable[[str], Any] | None = None,
        lock_timeout_ms: int = 5000,
    ) -> None:
        self._lock = threading.Lock()
        self._conn = (connect_fn or _connect_postgres)(database_url)
        with self._lock:
            try:
                cur = self._conn.cursor()
                cur.execute(f"SET LOCAL lock_timeout = '{int(lock_timeout_ms)}ms'")
                for stmt in _PG_SCHEMA.strip().split(";"):
                    s = stmt.strip()
                    if s:
                        cur.execute(s)
                for col_name, col_def in (
                    ("language", "TEXT NOT NULL DEFAULT 'en'"),
                    ("reason_code", "TEXT NOT NULL DEFAULT 'CUSTOMER_NOT_REACHABLE'"),
                    ("pending_action", "TEXT"),
                    ("proposed_line1", "TEXT"),
                    ("proposed_landmark", "TEXT"),
                    ("proposed_city", "TEXT"),
                    ("proposed_pincode", "TEXT"),
                    ("proposed_rto_reason", "TEXT"),
                    ("ndr_city", "TEXT"),
                    ("ndr_pincode", "TEXT"),
                    ("ndr_attempted_at", "TEXT"),
                    ("human_takeover", "BOOLEAN NOT NULL DEFAULT FALSE"),
                    ("last_customer_reply_at", "TEXT"),
                    ("chat_token", "TEXT"),
                    ("started_by", "TEXT NOT NULL DEFAULT 'eval'"),
                    ("brand", "TEXT NOT NULL DEFAULT ''"),
                ):
                    cur.execute(f"ALTER TABLE conversations ADD COLUMN IF NOT EXISTS {col_name} {col_def}")
                cur.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_conversations_chat_token ON conversations(chat_token)"
                )
                cur.execute("ALTER TABLE outreach_jobs ADD COLUMN IF NOT EXISTS voice_called_at TEXT")
                self._conn.commit()
            except Exception as exc:
                self._conn.rollback()
                raise RuntimeError(
                    f"Postgres agent store migration failed (lock_timeout={lock_timeout_ms}ms): {exc}"
                ) from exc

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _run_tx(self, fn):
        with self._lock:
            try:
                cur = self._conn.cursor()
                res = fn(cur)
                self._conn.commit()
                return res
            except Exception:
                self._conn.rollback()
                raise

    def is_phone_opted_out(self, phone_hash: str) -> bool:
        def _tx(cur) -> bool:
            cur.execute("SELECT 1 FROM opted_out_phones WHERE phone_hash = %s", (phone_hash,))
            return cur.fetchone() is not None

        return self._run_tx(_tx)

    def mark_phone_opted_out(self, phone_hash: str, *, awb: str, reason: str = "STOP") -> None:
        def _tx(cur):
            now = _utc_now_iso()
            cur.execute(
                """
                INSERT INTO opted_out_phones (phone_hash, awb, reason, created_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (phone_hash) DO NOTHING
                """,
                (phone_hash, awb, reason, now),
            )

        self._run_tx(_tx)

    def create_conversation(
        self,
        *,
        conversation_id: str,
        awb: str,
        attempt_no: int,
        phone_hash: str,
        state: str,
        language: str = "en",
        reason_code: str = "CUSTOMER_NOT_REACHABLE",
        ndr_city: str | None = None,
        ndr_pincode: str | None = None,
        ndr_attempted_at: str | None = None,
        pending_action: str | None = None,
        started_by: str = "eval",
        brand: str = "",
    ) -> ConversationRecord:
        def _tx(cur) -> ConversationRecord:
            now = _utc_now_iso()
            token = secrets.token_urlsafe(32)
            cur.execute(
                """
                INSERT INTO conversations (
                    conversation_id, awb, attempt_no, phone_hash, state, language, reason_code,
                    pending_action, proposed_date, proposed_slot, proposed_line1,
                    proposed_landmark, proposed_city, proposed_pincode, proposed_rto_reason,
                    ndr_city, ndr_pincode, ndr_attempted_at, idempotency_key, action_fingerprint, needs_ops,
                    chat_token, started_by, brand, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NULL, NULL, NULL, NULL, NULL, NULL, NULL, %s, %s, %s, NULL, NULL, FALSE, %s, %s, %s, %s, %s)
                """,
                (
                    conversation_id,
                    awb,
                    int(attempt_no),
                    phone_hash,
                    state,
                    language,
                    reason_code,
                    pending_action,
                    ndr_city,
                    ndr_pincode,
                    ndr_attempted_at,
                    token,
                    started_by,
                    brand,
                    now,
                    now,
                ),
            )
            cur.execute("SELECT * FROM conversations WHERE conversation_id = %s", (conversation_id,))
            return _row_to_conv(cur.fetchone())

        return self._run_tx(_tx)

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        def _tx(cur) -> ConversationRecord | None:
            cur.execute("SELECT * FROM conversations WHERE conversation_id = %s", (conversation_id,))
            row = cur.fetchone()
            return _row_to_conv(row) if row is not None else None

        return self._run_tx(_tx)

    def get_conversation_by_token(self, chat_token: str) -> ConversationRecord | None:
        if not chat_token or not chat_token.strip():
            return None

        def _tx(cur) -> ConversationRecord | None:
            cur.execute("SELECT * FROM conversations WHERE chat_token = %s", (chat_token,))
            row = cur.fetchone()
            return _row_to_conv(row) if row is not None else None

        return self._run_tx(_tx)

    def get_latest_conversation_by_awb(self, awb: str) -> ConversationRecord | None:
        def _tx(cur) -> ConversationRecord | None:
            cur.execute("SELECT * FROM conversations WHERE awb = %s ORDER BY created_at DESC LIMIT 1", (awb,))
            row = cur.fetchone()
            return _row_to_conv(row) if row is not None else None

        return self._run_tx(_tx)

    def update_conversation(
        self,
        conversation_id: str,
        *,
        state: str | None = None,
        language: str | None = None,
        pending_action: str | None = None,
        proposed_date: str | None = None,
        proposed_slot: str | None = None,
        proposed_line1: str | None = None,
        proposed_landmark: str | None = None,
        proposed_city: str | None = None,
        proposed_pincode: str | None = None,
        proposed_rto_reason: str | None = None,
        idempotency_key: str | None = None,
        action_fingerprint: str | None = None,
        needs_ops: bool | None = None,
        human_takeover: bool | None = None,
        last_customer_reply_at: str | None = None,
        clear_proposed: bool = False,
    ) -> ConversationRecord:
        def _tx(cur) -> ConversationRecord:
            cur.execute(
                "SELECT * FROM conversations WHERE conversation_id = %s FOR UPDATE",
                (conversation_id,),
            )
            row = cur.fetchone()
            if row is None:
                raise KeyError(f"Conversation not found: {conversation_id}")
            cur_rec = _row_to_conv(row)
            new_state = state if state is not None else cur_rec.state
            new_lang = language if language is not None else cur_rec.language
            new_action = pending_action if pending_action is not None else cur_rec.pending_action
            new_date = None if clear_proposed else (proposed_date if proposed_date is not None else cur_rec.proposed_date)
            new_slot = None if clear_proposed else (proposed_slot if proposed_slot is not None else cur_rec.proposed_slot)
            new_line1 = None if clear_proposed else (proposed_line1 if proposed_line1 is not None else cur_rec.proposed_line1)
            new_lm = None if clear_proposed else (proposed_landmark if proposed_landmark is not None else cur_rec.proposed_landmark)
            new_city = None if clear_proposed else (proposed_city if proposed_city is not None else cur_rec.proposed_city)
            new_pin = None if clear_proposed else (proposed_pincode if proposed_pincode is not None else cur_rec.proposed_pincode)
            new_rto = None if clear_proposed else (proposed_rto_reason if proposed_rto_reason is not None else cur_rec.proposed_rto_reason)
            new_idem = idempotency_key if idempotency_key is not None else cur_rec.idempotency_key
            new_fp = action_fingerprint if action_fingerprint is not None else cur_rec.action_fingerprint
            new_ops = bool(needs_ops) if needs_ops is not None else bool(cur_rec.needs_ops)
            new_takeover = bool(human_takeover) if human_takeover is not None else bool(cur_rec.human_takeover)
            new_reply_at = last_customer_reply_at if last_customer_reply_at is not None else cur_rec.last_customer_reply_at
            now = _utc_now_iso()
            cur.execute(
                """
                UPDATE conversations
                SET state = %s, language = %s, pending_action = %s, proposed_date = %s, proposed_slot = %s,
                    proposed_line1 = %s, proposed_landmark = %s, proposed_city = %s,
                    proposed_pincode = %s, proposed_rto_reason = %s,
                    idempotency_key = %s, action_fingerprint = %s, needs_ops = %s,
                    human_takeover = %s, last_customer_reply_at = %s, updated_at = %s
                WHERE conversation_id = %s
                """,
                (
                    new_state,
                    new_lang,
                    new_action,
                    new_date,
                    new_slot,
                    new_line1,
                    new_lm,
                    new_city,
                    new_pin,
                    new_rto,
                    new_idem,
                    new_fp,
                    new_ops,
                    new_takeover,
                    new_reply_at,
                    now,
                    conversation_id,
                ),
            )
            cur.execute("SELECT * FROM conversations WHERE conversation_id = %s", (conversation_id,))
            return _row_to_conv(cur.fetchone())

        return self._run_tx(_tx)

    def add_message(self, conversation_id: str, role: str, content: str) -> None:
        def _tx(cur):
            now = _utc_now_iso()
            cur.execute(
                "INSERT INTO conversation_messages (conversation_id, role, content, created_at) VALUES (%s, %s, %s, %s)",
                (conversation_id, role, content, now),
            )

        self._run_tx(_tx)

    def list_messages(self, conversation_id: str) -> list[dict[str, str]]:
        def _tx(cur) -> list[dict[str, str]]:
            cur.execute(
                "SELECT role, content, created_at FROM conversation_messages WHERE conversation_id = %s ORDER BY id ASC",
                (conversation_id,),
            )
            return [{"role": r["role"], "content": r["content"], "created_at": r["created_at"]} for r in cur.fetchall()]

        return self._run_tx(_tx)

    def add_shipment_event(
        self,
        awb: str,
        event_type: str,
        details: dict[str, Any] | None = None,
        *,
        conversation_id: str | None = None,
    ) -> ShipmentEventRecord:
        serialized = json.dumps(details or {}, separators=(",", ":"), ensure_ascii=False)

        def _tx(cur) -> ShipmentEventRecord:
            now = _utc_now_iso()
            cur.execute(
                """
                INSERT INTO shipment_events (awb, conversation_id, event_type, details_json, created_at)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING *
                """,
                (awb, conversation_id, event_type, serialized, now),
            )
            return _row_to_event(cur.fetchone())

        return self._run_tx(_tx)

    def get_shipment_timeline(self, awb: str) -> list[ShipmentEventRecord]:
        def _tx(cur) -> list[ShipmentEventRecord]:
            cur.execute("SELECT * FROM shipment_events WHERE awb = %s ORDER BY id ASC", (awb,))
            return [_row_to_event(r) for r in cur.fetchall()]

        return self._run_tx(_tx)

    def claim_and_start_outreach(
        self,
        *,
        awb: str,
        attempt_no: int,
        conversation_id: str,
        phone_hash: str,
        state: str,
        language: str,
        reason_code: str,
        ndr_city: str | None,
        ndr_pincode: str | None,
        ndr_attempted_at: str | None = None,
        pending_action: str | None,
        greeting: str,
        now_iso: str,
        brand: str = "",
    ) -> OutreachJobRecord | None:
        def _tx(cur) -> OutreachJobRecord | None:
            cur.execute(
                "SELECT * FROM outreach_jobs WHERE awb = %s AND attempt_no = %s FOR UPDATE",
                (awb, int(attempt_no)),
            )
            if cur.fetchone() is not None:
                return None

            cur.execute("SELECT 1 FROM opted_out_phones WHERE phone_hash = %s", (phone_hash,))
            if cur.fetchone() is not None:
                cur.execute(
                    """
                    INSERT INTO outreach_jobs (
                        awb, attempt_no, conversation_id, phone_hash, status,
                        initial_sent_at, reminder_sent_at, ops_flagged_at
                    ) VALUES (%s, %s, NULL, %s, 'OPTED_OUT_SKIPPED', %s, NULL, NULL)
                    ON CONFLICT (awb, attempt_no) DO NOTHING
                    """,
                    (awb, int(attempt_no), phone_hash, now_iso),
                )
                details = json.dumps({"phone_hash": phone_hash, "attempt_no": int(attempt_no)}, separators=(",", ":"))
                cur.execute(
                    "INSERT INTO shipment_events (awb, conversation_id, event_type, details_json, created_at) VALUES (%s, NULL, 'conversation_blocked_opted_out', %s, %s)",
                    (awb, details, now_iso),
                )
                return None

            token = secrets.token_urlsafe(32)
            cur.execute(
                """
                INSERT INTO conversations (
                    conversation_id, awb, attempt_no, phone_hash, state, language, reason_code,
                    pending_action, proposed_date, proposed_slot, proposed_line1,
                    proposed_landmark, proposed_city, proposed_pincode, proposed_rto_reason,
                    ndr_city, ndr_pincode, ndr_attempted_at, idempotency_key, action_fingerprint, needs_ops,
                    human_takeover, last_customer_reply_at, chat_token, started_by, brand, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NULL, NULL, NULL, NULL, NULL, NULL, NULL, %s, %s, %s, NULL, NULL, FALSE, FALSE, NULL, %s, 'outreach', %s, %s, %s)
                """,
                (
                    conversation_id,
                    awb,
                    int(attempt_no),
                    phone_hash,
                    state,
                    language,
                    reason_code,
                    pending_action,
                    ndr_city,
                    ndr_pincode,
                    ndr_attempted_at,
                    token,
                    brand,
                    now_iso,
                    now_iso,
                ),
            )
            cur.execute(
                "INSERT INTO conversation_messages (conversation_id, role, content, created_at) VALUES (%s, 'assistant', %s, %s)",
                (conversation_id, greeting, now_iso),
            )
            details = json.dumps(
                {"attempt_no": int(attempt_no), "reason_code": reason_code, "language": language, "auto_outreach": True},
                separators=(",", ":"),
            )
            cur.execute(
                "INSERT INTO shipment_events (awb, conversation_id, event_type, details_json, created_at) VALUES (%s, %s, 'conversation_started', %s, %s)",
                (awb, conversation_id, details, now_iso),
            )
            cur.execute(
                """
                INSERT INTO outreach_jobs (
                    awb, attempt_no, conversation_id, phone_hash, status,
                    initial_sent_at, reminder_sent_at, ops_flagged_at
                ) VALUES (%s, %s, %s, %s, 'STARTED', %s, NULL, NULL)
                """,
                (awb, int(attempt_no), conversation_id, phone_hash, now_iso),
            )
            cur.execute(
                "SELECT * FROM outreach_jobs WHERE awb = %s AND attempt_no = %s",
                (awb, int(attempt_no)),
            )
            return _row_to_outreach(cur.fetchone())

        return self._run_tx(_tx)

    def list_active_outreach_jobs(self) -> list[tuple[OutreachJobRecord, ConversationRecord]]:
        def _tx(cur) -> list[tuple[OutreachJobRecord, ConversationRecord]]:
            cur.execute(
                """
                SELECT j.*, c.state AS c_state, c.language AS c_language, c.reason_code AS c_reason_code,
                       c.pending_action AS c_pending_action, c.proposed_date AS c_proposed_date,
                       c.proposed_slot AS c_proposed_slot, c.proposed_line1 AS c_proposed_line1,
                       c.proposed_landmark AS c_proposed_landmark, c.proposed_city AS c_proposed_city,
                       c.proposed_pincode AS c_proposed_pincode, c.proposed_rto_reason AS c_proposed_rto_reason,
                       c.ndr_city AS c_ndr_city, c.ndr_pincode AS c_ndr_pincode,
                       c.idempotency_key AS c_idempotency_key, c.action_fingerprint AS c_action_fingerprint,
                       c.needs_ops AS c_needs_ops, c.human_takeover AS c_human_takeover,
                       c.last_customer_reply_at AS c_last_customer_reply_at,
                       c.brand AS c_brand, c.created_at AS c_created_at, c.updated_at AS c_updated_at
                FROM outreach_jobs j
                JOIN conversations c ON j.conversation_id = c.conversation_id
                WHERE j.status IN ('STARTED', 'REMINDED')
                ORDER BY j.initial_sent_at ASC
                """
            )
            out: list[tuple[OutreachJobRecord, ConversationRecord]] = []
            for r in cur.fetchall():
                job = _row_to_outreach(r)
                conv = ConversationRecord(
                    conversation_id=r["conversation_id"],
                    awb=r["awb"],
                    attempt_no=int(r["attempt_no"]),
                    phone_hash=r["phone_hash"],
                    state=r["c_state"],
                    language=r["c_language"],
                    reason_code=r["c_reason_code"],
                    pending_action=r["c_pending_action"],
                    proposed_date=r["c_proposed_date"],
                    proposed_slot=r["c_proposed_slot"],
                    proposed_line1=r["c_proposed_line1"],
                    proposed_landmark=r["c_proposed_landmark"],
                    proposed_city=r["c_proposed_city"],
                    proposed_pincode=r["c_proposed_pincode"],
                    proposed_rto_reason=r["c_proposed_rto_reason"],
                    ndr_city=r["c_ndr_city"],
                    ndr_pincode=r["c_ndr_pincode"],
                    idempotency_key=r["c_idempotency_key"],
                    action_fingerprint=r["c_action_fingerprint"],
                    needs_ops=bool(r["c_needs_ops"]),
                    human_takeover=bool(r["c_human_takeover"]),
                    last_customer_reply_at=r["c_last_customer_reply_at"],
                    brand=r["c_brand"] or "",
                    created_at=r["c_created_at"],
                    updated_at=r["c_updated_at"],
                )
                out.append((job, conv))
            return out

        return self._run_tx(_tx)

    def mark_outreach_reminded(
        self,
        *,
        awb: str,
        attempt_no: int,
        conversation_id: str,
        reminder_text: str,
        now_iso: str,
    ) -> None:
        def _tx(cur) -> None:
            cur.execute(
                "UPDATE outreach_jobs SET status = 'REMINDED', reminder_sent_at = %s WHERE awb = %s AND attempt_no = %s AND status = 'STARTED'",
                (now_iso, awb, int(attempt_no)),
            )
            cur.execute(
                "INSERT INTO conversation_messages (conversation_id, role, content, created_at) VALUES (%s, 'assistant', %s, %s)",
                (conversation_id, reminder_text, now_iso),
            )
            cur.execute(
                "INSERT INTO shipment_events (awb, conversation_id, event_type, details_json, created_at) VALUES (%s, %s, 'reminder_sent', '{}', %s)",
                (awb, conversation_id, now_iso),
            )

        self._run_tx(_tx)

    def mark_outreach_ops(
        self,
        *,
        awb: str,
        attempt_no: int,
        conversation_id: str,
        reason: str,
        now_iso: str,
    ) -> None:
        def _tx(cur) -> None:
            cur.execute(
                "UPDATE outreach_jobs SET status = 'NEEDS_OPS', ops_flagged_at = %s WHERE awb = %s AND attempt_no = %s",
                (now_iso, awb, int(attempt_no)),
            )
            cur.execute(
                "UPDATE conversations SET state = 'NEEDS_OPS', needs_ops = TRUE, updated_at = %s WHERE conversation_id = %s",
                (now_iso, conversation_id),
            )
            details = json.dumps({"reason": reason}, separators=(",", ":"))
            cur.execute(
                "INSERT INTO shipment_events (awb, conversation_id, event_type, details_json, created_at) VALUES (%s, %s, 'flagged_for_ops', %s, %s)",
                (awb, conversation_id, details, now_iso),
            )

        self._run_tx(_tx)

    def get_outreach_cursor(self) -> OutreachCursorRecord:
        def _tx(cur) -> OutreachCursorRecord:
            cur.execute("SELECT * FROM outreach_cursor WHERE id = 1")
            row = cur.fetchone()
            if row is None:
                return OutreachCursorRecord(next_page=1, last_total_pages=1, full_pass_done=False)
            return OutreachCursorRecord(
                next_page=int(row["next_page"]),
                last_total_pages=int(row["last_total_pages"]),
                full_pass_done=bool(row["full_pass_done"]),
            )

        return self._run_tx(_tx)

    def save_outreach_cursor(
        self,
        *,
        next_page: int,
        last_total_pages: int,
        full_pass_done: bool,
    ) -> None:
        def _tx(cur) -> None:
            now = _utc_now_iso()
            cur.execute(
                """
                INSERT INTO outreach_cursor (id, next_page, last_total_pages, full_pass_done, updated_at)
                VALUES (1, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    next_page = EXCLUDED.next_page,
                    last_total_pages = EXCLUDED.last_total_pages,
                    full_pass_done = EXCLUDED.full_pass_done,
                    updated_at = EXCLUDED.updated_at
                """,
                (int(next_page), int(last_total_pages), bool(full_pass_done), now),
            )

        self._run_tx(_tx)

    def list_conversations(
        self,
        *,
        filter_mode: str = "needs_attention",
        state: str | None = None,
        reason_code: str | None = None,
        language: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> list[ConversationRecord]:
        where_sql, params = _build_conversation_where(
            "%s",
            bool_true="TRUE",
            filter_mode=filter_mode,
            state=state,
            reason_code=reason_code,
            language=language,
            search=search,
        )
        sql = f"SELECT * FROM conversations {where_sql} ORDER BY updated_at DESC LIMIT %s"
        params.append(max(1, min(int(limit), 500)))

        def _tx(cur) -> list[ConversationRecord]:
            cur.execute(sql, tuple(params))
            return [_row_to_conv(r) for r in cur.fetchall()]

        return self._run_tx(_tx)

    def get_ops_metrics(self) -> dict[str, Any]:
        def _tx(cur) -> dict[str, Any]:
            cur.execute("SELECT * FROM conversations")
            convs = [_row_to_conv(r) for r in cur.fetchall()]
            cur.execute("SELECT * FROM shipment_events ORDER BY id ASC")
            events = [_row_to_event(r) for r in cur.fetchall()]
            return _compute_ops_metrics(convs, events)

        return self._run_tx(_tx)

    def claim_voice_call(
        self,
        *,
        awb: str,
        attempt_no: int,
        conversation_id: str,
        phone_hash: str,
        now_iso: str,
    ) -> bool:
        def _tx(cur) -> bool:
            cur.execute(
                "SELECT voice_called_at FROM outreach_jobs WHERE awb = %s AND attempt_no = %s FOR UPDATE",
                (awb, int(attempt_no)),
            )
            row = cur.fetchone()
            if row is not None:
                if row["voice_called_at"] is not None:
                    return False
                cur.execute(
                    "UPDATE outreach_jobs SET voice_called_at = %s WHERE awb = %s AND attempt_no = %s",
                    (now_iso, awb, int(attempt_no)),
                )
                return True
            cur.execute(
                """
                INSERT INTO outreach_jobs (
                    awb, attempt_no, conversation_id, phone_hash, status,
                    initial_sent_at, reminder_sent_at, ops_flagged_at, voice_called_at
                ) VALUES (%s, %s, %s, %s, 'REMINDED', %s, %s, NULL, %s)
                """,
                (awb, int(attempt_no), conversation_id, phone_hash, now_iso, now_iso, now_iso),
            )
            return True

        return self._run_tx(_tx)

    def claim_telnyx_webhook_event(
        self,
        *,
        event_id: str | None,
        call_control_id: str | None,
        event_type: str,
    ) -> bool:
        keys: list[str] = []
        if event_id and event_id.strip():
            keys.append(f"id:{event_id.strip()}")
        if call_control_id and call_control_id.strip():
            keys.append(f"cc:{call_control_id.strip()}:{event_type.strip()}")
        if not keys:
            return True

        def _tx(cur) -> bool:
            now = _utc_now_iso()
            for k in keys:
                cur.execute("SELECT 1 FROM telnyx_webhook_events WHERE dedup_key = %s", (k,))
                if cur.fetchone() is not None:
                    return False
            for k in keys:
                cur.execute(
                    "INSERT INTO telnyx_webhook_events (dedup_key, event_type, call_control_id, created_at) VALUES (%s, %s, %s, %s)",
                    (k, event_type, call_control_id, now),
                )
            return True

        return self._run_tx(_tx)


def create_agent_store(
    db_path: str | Path = "dellivery_tms.db",
    *,
    database_url: str | None = None,
) -> SQLiteAgentStore | PostgresAgentStore:
    """Return PostgresAgentStore when DATABASE_URL is set, else SQLiteAgentStore."""
    url = database_url if database_url is not None else os.environ.get("DATABASE_URL")
    if isinstance(url, str) and url.strip():
        return PostgresAgentStore(url.strip())
    return SQLiteAgentStore(db_path)
