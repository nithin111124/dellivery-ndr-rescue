"""Dual SQLite / Postgres persistence for conversations, opt-outs, and shipment timelines."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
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
    idempotency_key: str | None = None
    action_fingerprint: str | None = None
    needs_ops: bool = False
    created_at: str = ""
    updated_at: str = ""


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
        pending_action: str | None = None,
    ) -> ConversationRecord: ...
    def get_conversation(self, conversation_id: str) -> ConversationRecord | None: ...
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
    idempotency_key     TEXT,
    action_fingerprint  TEXT,
    needs_ops           INTEGER NOT NULL DEFAULT 0,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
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
    idempotency_key     TEXT,
    action_fingerprint  TEXT,
    needs_ops           BOOLEAN NOT NULL DEFAULT FALSE,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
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
        idempotency_key=row["idempotency_key"],
        action_fingerprint=row["action_fingerprint"],
        needs_ops=bool(row["needs_ops"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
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
            ):
                if col_name not in existing_cols:
                    self._conn.execute(f"ALTER TABLE conversations ADD COLUMN {col_name} {col_def}")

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
        pending_action: str | None = None,
    ) -> ConversationRecord:
        def _tx() -> ConversationRecord:
            now = _utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO conversations (
                    conversation_id, awb, attempt_no, phone_hash, state, language, reason_code,
                    pending_action, proposed_date, proposed_slot, proposed_line1,
                    proposed_landmark, proposed_city, proposed_pincode, proposed_rto_reason,
                    ndr_city, ndr_pincode, idempotency_key, action_fingerprint, needs_ops, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL, ?, ?, NULL, NULL, 0, ?, ?)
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
            now = _utc_now_iso()
            self._conn.execute(
                """
                UPDATE conversations
                SET state = ?, language = ?, pending_action = ?, proposed_date = ?, proposed_slot = ?,
                    proposed_line1 = ?, proposed_landmark = ?, proposed_city = ?,
                    proposed_pincode = ?, proposed_rto_reason = ?,
                    idempotency_key = ?, action_fingerprint = ?, needs_ops = ?, updated_at = ?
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


class PostgresAgentStore:
    """Thread-safe Postgres store for conversations, opt-outs, and shipment timelines."""

    def __init__(
        self,
        database_url: str,
        *,
        connect_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._conn = (connect_fn or _connect_postgres)(database_url)
        with self._lock:
            cur = self._conn.cursor()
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
            ):
                cur.execute(f"ALTER TABLE conversations ADD COLUMN IF NOT EXISTS {col_name} {col_def}")
            self._conn.commit()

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
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT 1 FROM opted_out_phones WHERE phone_hash = %s", (phone_hash,))
            return cur.fetchone() is not None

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
        pending_action: str | None = None,
    ) -> ConversationRecord:
        def _tx(cur) -> ConversationRecord:
            now = _utc_now_iso()
            cur.execute(
                """
                INSERT INTO conversations (
                    conversation_id, awb, attempt_no, phone_hash, state, language, reason_code,
                    pending_action, proposed_date, proposed_slot, proposed_line1,
                    proposed_landmark, proposed_city, proposed_pincode, proposed_rto_reason,
                    ndr_city, ndr_pincode, idempotency_key, action_fingerprint, needs_ops, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NULL, NULL, NULL, NULL, NULL, NULL, NULL, %s, %s, NULL, NULL, FALSE, %s, %s)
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
                    now,
                    now,
                ),
            )
            cur.execute("SELECT * FROM conversations WHERE conversation_id = %s", (conversation_id,))
            return _row_to_conv(cur.fetchone())

        return self._run_tx(_tx)

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT * FROM conversations WHERE conversation_id = %s", (conversation_id,))
            row = cur.fetchone()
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
            now = _utc_now_iso()
            cur.execute(
                """
                UPDATE conversations
                SET state = %s, language = %s, pending_action = %s, proposed_date = %s, proposed_slot = %s,
                    proposed_line1 = %s, proposed_landmark = %s, proposed_city = %s,
                    proposed_pincode = %s, proposed_rto_reason = %s,
                    idempotency_key = %s, action_fingerprint = %s, needs_ops = %s, updated_at = %s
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
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT role, content, created_at FROM conversation_messages WHERE conversation_id = %s ORDER BY id ASC",
                (conversation_id,),
            )
            return [{"role": r["role"], "content": r["content"], "created_at": r["created_at"]} for r in cur.fetchall()]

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
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT * FROM shipment_events WHERE awb = %s ORDER BY id ASC", (awb,))
            return [_row_to_event(r) for r in cur.fetchall()]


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
