"""SQLite WAL-backed pre-send idempotency store for write operations."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable
import uuid

from .models import WriteRecord, WriteStatus

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS idempotent_writes (
    action_fingerprint TEXT PRIMARY KEY,
    idempotency_key    TEXT NOT NULL UNIQUE,
    tenant_key         TEXT NOT NULL,
    awb                TEXT NOT NULL,
    attempt_no         INTEGER NOT NULL,
    action_type        TEXT NOT NULL,
    endpoint           TEXT NOT NULL,
    request_body_json  TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('PENDING', 'CONFIRMED', 'UNKNOWN', 'FAILED_DEFINITE')),
    attempts_count     INTEGER NOT NULL DEFAULT 0,
    http_status        INTEGER,
    response_json      TEXT,
    last_error         TEXT,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_idempotent_writes_status ON idempotent_writes(status);
"""


def canonicalize_body(body: dict[str, Any]) -> str:
    """Serialize a request body deterministically for fingerprinting and wire send."""
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_action_fingerprint(
    tenant_key: str,
    awb: str,
    attempt_no: int,
    action_type: str,
    body: dict[str, Any],
) -> tuple[str, str]:
    """Compute SHA-256 fingerprint over (tenant, awb, attempt_no, action_type, body)."""
    canonical_body = canonicalize_body(body)
    payload = json.dumps(
        [tenant_key, awb, int(attempt_no), action_type, canonical_body],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return fingerprint, canonical_body


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_record(row: sqlite3.Row) -> WriteRecord:
    return WriteRecord(
        action_fingerprint=row["action_fingerprint"],
        idempotency_key=row["idempotency_key"],
        tenant_key=row["tenant_key"],
        awb=row["awb"],
        attempt_no=int(row["attempt_no"]),
        action_type=row["action_type"],
        endpoint=row["endpoint"],
        request_body_json=row["request_body_json"],
        status=WriteStatus(row["status"]),
        attempts_count=int(row["attempts_count"]),
        http_status=row["http_status"],
        response_json=row["response_json"],
        last_error=row["last_error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class SQLiteIdempotencyStore:
    """Thread-safe SQLite store persisting Idempotency-Keys before HTTP writes."""

    def __init__(self, db_path: str | Path) -> None:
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
            self._conn.executescript(_SCHEMA_SQL)

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _run_immediate(self, fn):
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                result = fn()
                self._conn.execute("COMMIT")
                return result
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def acquire_or_create_write(
        self,
        *,
        tenant_key: str,
        awb: str,
        attempt_no: int,
        action_type: str,
        endpoint: str,
        body: dict[str, Any],
    ) -> WriteRecord:
        """Persist a new PENDING write before sending, or load an existing one."""
        fingerprint, canonical_body = compute_action_fingerprint(
            tenant_key, awb, attempt_no, action_type, body
        )

        def _tx() -> WriteRecord:
            row = self._conn.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            now = _utc_now_iso()
            if row is not None:
                record = _row_to_record(row)
                if record.status == WriteStatus.UNKNOWN:
                    self._conn.execute(
                        "UPDATE idempotent_writes SET status = ?, updated_at = ? "
                        "WHERE action_fingerprint = ?",
                        (WriteStatus.PENDING.value, now, fingerprint),
                    )
                    updated = self._conn.execute(
                        "SELECT * FROM idempotent_writes WHERE action_fingerprint = ?",
                        (fingerprint,),
                    ).fetchone()
                    return _row_to_record(updated)
                return record

            idem_key = str(uuid.uuid4())
            self._conn.execute(
                """
                INSERT INTO idempotent_writes (
                    action_fingerprint, idempotency_key, tenant_key, awb, attempt_no,
                    action_type, endpoint, request_body_json, status, attempts_count,
                    http_status, response_json, last_error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, NULL, NULL, ?, ?)
                """,
                (
                    fingerprint,
                    idem_key,
                    tenant_key,
                    awb,
                    int(attempt_no),
                    action_type,
                    endpoint,
                    canonical_body,
                    WriteStatus.PENDING.value,
                    now,
                    now,
                ),
            )
            inserted = self._conn.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            return _row_to_record(inserted)

        return self._run_immediate(_tx)

    def increment_attempt(self, action_fingerprint: str) -> WriteRecord:
        """Increment attempts_count and ensure status is PENDING before an HTTP send."""

        def _tx() -> WriteRecord:
            now = _utc_now_iso()
            self._conn.execute(
                """
                UPDATE idempotent_writes
                SET attempts_count = attempts_count + 1,
                    status = ?,
                    updated_at = ?
                WHERE action_fingerprint = ?
                """,
                (WriteStatus.PENDING.value, now, action_fingerprint),
            )
            row = self._conn.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = ?",
                (action_fingerprint,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown action_fingerprint: {action_fingerprint}")
            return _row_to_record(row)

        return self._run_immediate(_tx)

    def mark_confirmed(
        self,
        action_fingerprint: str,
        *,
        http_status: int,
        response_data: dict[str, Any],
    ) -> WriteRecord:
        """Mark a write CONFIRMED only after receiving a 2xx HTTP response."""
        serialized = json.dumps(response_data, separators=(",", ":"), ensure_ascii=False)

        def _tx() -> WriteRecord:
            now = _utc_now_iso()
            self._conn.execute(
                """
                UPDATE idempotent_writes
                SET status = ?,
                    http_status = ?,
                    response_json = ?,
                    last_error = NULL,
                    updated_at = ?
                WHERE action_fingerprint = ?
                """,
                (
                    WriteStatus.CONFIRMED.value,
                    int(http_status),
                    serialized,
                    now,
                    action_fingerprint,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = ?",
                (action_fingerprint,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown action_fingerprint: {action_fingerprint}")
            return _row_to_record(row)

        return self._run_immediate(_tx)

    def mark_unknown(
        self,
        action_fingerprint: str,
        *,
        last_error: str,
        http_status: int | None = None,
    ) -> WriteRecord:
        """Mark a write UNKNOWN when all retries fail without confirmation."""

        def _tx() -> WriteRecord:
            now = _utc_now_iso()
            self._conn.execute(
                """
                UPDATE idempotent_writes
                SET status = ?,
                    http_status = COALESCE(?, http_status),
                    last_error = ?,
                    updated_at = ?
                WHERE action_fingerprint = ?
                """,
                (
                    WriteStatus.UNKNOWN.value,
                    http_status,
                    last_error,
                    now,
                    action_fingerprint,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = ?",
                (action_fingerprint,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown action_fingerprint: {action_fingerprint}")
            return _row_to_record(row)

        return self._run_immediate(_tx)

    def mark_failed_definite(
        self,
        action_fingerprint: str,
        *,
        http_status: int,
        last_error: str,
    ) -> WriteRecord:
        """Mark a write FAILED_DEFINITE on deterministic 4xx client/validation errors."""

        def _tx() -> WriteRecord:
            now = _utc_now_iso()
            self._conn.execute(
                """
                UPDATE idempotent_writes
                SET status = ?,
                    http_status = ?,
                    last_error = ?,
                    updated_at = ?
                WHERE action_fingerprint = ?
                """,
                (
                    WriteStatus.FAILED_DEFINITE.value,
                    int(http_status),
                    last_error,
                    now,
                    action_fingerprint,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = ?",
                (action_fingerprint,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown action_fingerprint: {action_fingerprint}")
            return _row_to_record(row)

        return self._run_immediate(_tx)

    def get_write_record(self, key_or_fingerprint: str) -> WriteRecord | None:
        """Fetch a write record by either idempotency_key or action_fingerprint."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM idempotent_writes
                WHERE action_fingerprint = ? OR idempotency_key = ?
                """,
                (key_or_fingerprint, key_or_fingerprint),
            ).fetchone()
            return _row_to_record(row) if row is not None else None

    def list_unknown_writes(self) -> list[WriteRecord]:
        """List all writes currently in UNKNOWN state ordered oldest-first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM idempotent_writes WHERE status = ? ORDER BY created_at ASC",
                (WriteStatus.UNKNOWN.value,),
            ).fetchall()
            return [_row_to_record(row) for row in rows]


_PG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS idempotent_writes (
    action_fingerprint TEXT PRIMARY KEY,
    idempotency_key    TEXT NOT NULL UNIQUE,
    tenant_key         TEXT NOT NULL,
    awb                TEXT NOT NULL,
    attempt_no         INTEGER NOT NULL,
    action_type        TEXT NOT NULL,
    endpoint           TEXT NOT NULL,
    request_body_json  TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('PENDING', 'CONFIRMED', 'UNKNOWN', 'FAILED_DEFINITE')),
    attempts_count     INTEGER NOT NULL DEFAULT 0,
    http_status        INTEGER,
    response_json      TEXT,
    last_error         TEXT,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_idempotent_writes_status ON idempotent_writes(status);
"""


def _connect_postgres(database_url: str):
    """Connect to Postgres via psycopg (v3) or psycopg2, returning dict-like rows."""
    try:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(database_url, row_factory=dict_row)
    except ImportError:
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor

            return psycopg2.connect(database_url, cursor_factory=RealDictCursor)
        except ImportError as exc:
            raise RuntimeError(
                "DATABASE_URL is set to Postgres, but neither 'psycopg' nor 'psycopg2' is installed."
            ) from exc


class PostgresIdempotencyStore:
    """Thread-safe Postgres store persisting Idempotency-Keys before HTTP writes."""

    def __init__(
        self,
        database_url: str,
        *,
        connect_fn: Callable[[str], Any] | None = None,
        lock_timeout_ms: int = 5000,
    ) -> None:
        self._database_url = database_url
        self._lock = threading.Lock()
        self._conn = (connect_fn or _connect_postgres)(database_url)
        with self._lock:
            try:
                cur = self._conn.cursor()
                cur.execute(f"SET LOCAL lock_timeout = '{int(lock_timeout_ms)}ms'")
                for stmt in _PG_SCHEMA_SQL.strip().split(";"):
                    s = stmt.strip()
                    if s:
                        cur.execute(s)
                self._conn.commit()
            except Exception as exc:
                self._conn.rollback()
                raise RuntimeError(
                    f"Postgres idempotency store migration failed (lock_timeout={lock_timeout_ms}ms): {exc}"
                ) from exc

    @property
    def db_path(self) -> str:
        return "postgres"

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _run_tx(self, fn):
        with self._lock:
            try:
                cur = self._conn.cursor()
                result = fn(cur)
                self._conn.commit()
                return result
            except Exception:
                self._conn.rollback()
                raise

    def acquire_or_create_write(
        self,
        *,
        tenant_key: str,
        awb: str,
        attempt_no: int,
        action_type: str,
        endpoint: str,
        body: dict[str, Any],
    ) -> WriteRecord:
        fingerprint, canonical_body = compute_action_fingerprint(
            tenant_key, awb, attempt_no, action_type, body
        )

        def _tx(cur) -> WriteRecord:
            cur.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = %s FOR UPDATE",
                (fingerprint,),
            )
            row = cur.fetchone()
            now = _utc_now_iso()
            if row is not None:
                record = _row_to_record(row)
                if record.status == WriteStatus.UNKNOWN:
                    cur.execute(
                        "UPDATE idempotent_writes SET status = %s, updated_at = %s "
                        "WHERE action_fingerprint = %s",
                        (WriteStatus.PENDING.value, now, fingerprint),
                    )
                    cur.execute(
                        "SELECT * FROM idempotent_writes WHERE action_fingerprint = %s",
                        (fingerprint,),
                    )
                    return _row_to_record(cur.fetchone())
                return record

            idem_key = str(uuid.uuid4())
            cur.execute(
                """
                INSERT INTO idempotent_writes (
                    action_fingerprint, idempotency_key, tenant_key, awb, attempt_no,
                    action_type, endpoint, request_body_json, status, attempts_count,
                    http_status, response_json, last_error, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 0, NULL, NULL, NULL, %s, %s)
                ON CONFLICT (action_fingerprint) DO NOTHING
                """,
                (
                    fingerprint,
                    idem_key,
                    tenant_key,
                    awb,
                    int(attempt_no),
                    action_type,
                    endpoint,
                    canonical_body,
                    WriteStatus.PENDING.value,
                    now,
                    now,
                ),
            )
            cur.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = %s",
                (fingerprint,),
            )
            return _row_to_record(cur.fetchone())

        return self._run_tx(_tx)

    def increment_attempt(self, action_fingerprint: str) -> WriteRecord:
        def _tx(cur) -> WriteRecord:
            now = _utc_now_iso()
            cur.execute(
                """
                UPDATE idempotent_writes
                SET attempts_count = attempts_count + 1,
                    status = %s,
                    updated_at = %s
                WHERE action_fingerprint = %s
                """,
                (WriteStatus.PENDING.value, now, action_fingerprint),
            )
            cur.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = %s",
                (action_fingerprint,),
            )
            row = cur.fetchone()
            if row is None:
                raise KeyError(f"Unknown action_fingerprint: {action_fingerprint}")
            return _row_to_record(row)

        return self._run_tx(_tx)

    def mark_confirmed(
        self,
        action_fingerprint: str,
        *,
        http_status: int,
        response_data: dict[str, Any],
    ) -> WriteRecord:
        serialized = json.dumps(response_data, separators=(",", ":"), ensure_ascii=False)

        def _tx(cur) -> WriteRecord:
            now = _utc_now_iso()
            cur.execute(
                """
                UPDATE idempotent_writes
                SET status = %s,
                    http_status = %s,
                    response_json = %s,
                    last_error = NULL,
                    updated_at = %s
                WHERE action_fingerprint = %s
                """,
                (
                    WriteStatus.CONFIRMED.value,
                    int(http_status),
                    serialized,
                    now,
                    action_fingerprint,
                ),
            )
            cur.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = %s",
                (action_fingerprint,),
            )
            row = cur.fetchone()
            if row is None:
                raise KeyError(f"Unknown action_fingerprint: {action_fingerprint}")
            return _row_to_record(row)

        return self._run_tx(_tx)

    def mark_unknown(
        self,
        action_fingerprint: str,
        *,
        last_error: str,
        http_status: int | None = None,
    ) -> WriteRecord:
        def _tx(cur) -> WriteRecord:
            now = _utc_now_iso()
            cur.execute(
                """
                UPDATE idempotent_writes
                SET status = %s,
                    http_status = COALESCE(%s, http_status),
                    last_error = %s,
                    updated_at = %s
                WHERE action_fingerprint = %s
                """,
                (
                    WriteStatus.UNKNOWN.value,
                    http_status,
                    last_error,
                    now,
                    action_fingerprint,
                ),
            )
            cur.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = %s",
                (action_fingerprint,),
            )
            row = cur.fetchone()
            if row is None:
                raise KeyError(f"Unknown action_fingerprint: {action_fingerprint}")
            return _row_to_record(row)

        return self._run_tx(_tx)

    def mark_failed_definite(
        self,
        action_fingerprint: str,
        *,
        http_status: int,
        last_error: str,
    ) -> WriteRecord:
        def _tx(cur) -> WriteRecord:
            now = _utc_now_iso()
            cur.execute(
                """
                UPDATE idempotent_writes
                SET status = %s,
                    http_status = %s,
                    last_error = %s,
                    updated_at = %s
                WHERE action_fingerprint = %s
                """,
                (
                    WriteStatus.FAILED_DEFINITE.value,
                    int(http_status),
                    last_error,
                    now,
                    action_fingerprint,
                ),
            )
            cur.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = %s",
                (action_fingerprint,),
            )
            row = cur.fetchone()
            if row is None:
                raise KeyError(f"Unknown action_fingerprint: {action_fingerprint}")
            return _row_to_record(row)

        return self._run_tx(_tx)

    def get_write_record(self, key_or_fingerprint: str) -> WriteRecord | None:
        def _tx(cur) -> WriteRecord | None:
            cur.execute(
                "SELECT * FROM idempotent_writes WHERE action_fingerprint = %s OR idempotency_key = %s",
                (key_or_fingerprint, key_or_fingerprint),
            )
            row = cur.fetchone()
            return _row_to_record(row) if row is not None else None

        return self._run_tx(_tx)

    def list_unknown_writes(self) -> list[WriteRecord]:
        def _tx(cur) -> list[WriteRecord]:
            cur.execute(
                "SELECT * FROM idempotent_writes WHERE status = %s ORDER BY created_at ASC",
                (WriteStatus.UNKNOWN.value,),
            )
            return [_row_to_record(row) for row in cur.fetchall()]

        return self._run_tx(_tx)


def create_idempotency_store(
    db_path: str | Path = "dellivery_tms.db",
    *,
    database_url: str | None = None,
) -> SQLiteIdempotencyStore | PostgresIdempotencyStore:
    """Return PostgresIdempotencyStore when DATABASE_URL is set, else SQLiteIdempotencyStore."""
    url = database_url if database_url is not None else os.environ.get("DATABASE_URL")
    if isinstance(url, str) and url.strip():
        return PostgresIdempotencyStore(url.strip())
    return SQLiteIdempotencyStore(db_path)
