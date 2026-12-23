"""Dellivery TMS Python client with rate limiting, retries, and SQLite idempotency."""

from __future__ import annotations

from datetime import date as date_type, datetime
import json
import logging
from pathlib import Path
import random
import time
from typing import Any, Callable, Iterator
from urllib.parse import quote

import httpx

from .exceptions import (
    TMSAuthError,
    TMSConfigError,
    TMSError,
    TMSNotFoundError,
    TMSRateLimitError,
    TMSServerError,
    TMSTransportError,
    TMSUnknownOutcomeError,
    TMSValidationError,
)
from .models import (
    NDRPage,
    VALID_NDR_STATUSES,
    WriteRecord,
    WriteResult,
    WriteStatus,
    validate_awb,
    validate_pincode,
    validate_reattempt_date,
    validate_slot,
)
from .rate_limiter import RateLimiter, parse_retry_after
from .security import SecretRegistry, hash_api_key, install_log_redaction
from .storage import PostgresIdempotencyStore, SQLiteIdempotencyStore, create_idempotency_store

logger = logging.getLogger("dellivery_tms.client")


def _parse_json_dict(response: httpx.Response) -> dict[str, Any]:
    if not response.content:
        return {}
    try:
        parsed = response.json()
    except ValueError:
        return {"raw_text": response.text}
    if isinstance(parsed, dict):
        return parsed
    return {"data": parsed}


def _extract_ndr_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("items", "events", "ndrs", "data"):
        candidate = payload.get(key)
        if isinstance(candidate, list):
            return candidate
    return []


class TMSClient:
    """Resilient synchronous client for the Dellivery TMS API."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        db_path: str | Path = "dellivery_tms.db",
        *,
        database_url: str | None = None,
        max_rpm: int = 30,
        window_seconds: float = 60.0,
        timeout: float = 10.0,
        max_retries: int = 3,
        max_rate_limit_retries: int = 5,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        backoff_jitter: float = 0.1,
        clock_fn: Callable[[], float] | None = None,
        wall_clock_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        transport: httpx.BaseTransport | None = None,
        pre_send_hook: Callable[[WriteRecord], None] | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise TMSConfigError("base_url must be a non-empty URL")
        if max_retries < 0:
            raise TMSConfigError("max_retries must be >= 0")
        if max_rate_limit_retries < 0:
            raise TMSConfigError("max_rate_limit_retries must be >= 0")

        self._base_url = base_url.strip().rstrip("/")
        self._default_api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self._secrets = SecretRegistry()
        if self._default_api_key:
            self._secrets.register(self._default_api_key)

        self._max_retries = int(max_retries)
        self._max_rate_limit_retries = int(max_rate_limit_retries)
        self._backoff_base = float(backoff_base)
        self._backoff_max = float(backoff_max)
        self._backoff_jitter = float(backoff_jitter)
        self._sleep_fn = sleep_fn or time.sleep
        self._pre_send_hook = pre_send_hook

        self._store = create_idempotency_store(db_path, database_url=database_url)
        self._limiter = RateLimiter(
            max_rpm=max_rpm,
            window_seconds=window_seconds,
            clock_fn=clock_fn,
            wall_clock_fn=wall_clock_fn,
            sleep_fn=self._sleep_fn,
        )
        self._http = httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            transport=transport,
        )
        install_log_redaction(self._secrets)

    def __repr__(self) -> str:
        return (
            f"TMSClient(base_url={self._base_url!r}, "
            f"has_default_api_key={self._default_api_key is not None}, "
            f"db_path={self._store.db_path!r})"
        )

    def __enter__(self) -> TMSClient:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()
        self._store.close()

    @property
    def store(self) -> SQLiteIdempotencyStore:
        return self._store

    def has_background_budget(self, api_key: str | None = None, *, reserve_for_live: int = 10) -> bool:
        """Return True when background outreach has budget without crowding live chats."""
        resolved = self._resolve_api_key(api_key)
        return self._limiter.has_background_budget(
            hash_api_key(resolved),
            reserve_for_live=reserve_for_live,
        )

    def _resolve_api_key(self, api_key: str | None) -> str:
        candidate = api_key if api_key is not None else self._default_api_key
        if not isinstance(candidate, str) or not candidate.strip():
            raise TMSConfigError("An API key must be supplied per request or on TMSClient")
        cleaned = candidate.strip()
        self._secrets.register(cleaned)
        install_log_redaction(self._secrets)
        return cleaned

    def _compute_backoff(self, failure_index: int) -> float:
        exponent = max(0, failure_index - 1)
        base_delay = min(self._backoff_max, self._backoff_base * (2**exponent))
        jitter = random.uniform(0.0, self._backoff_jitter) if self._backoff_jitter > 0 else 0.0
        return base_delay + jitter

    def _raise_for_4xx(self, status_code: int, message: str, body: str) -> None:
        safe_msg = self._secrets.scrub(message)
        safe_body = self._secrets.scrub(body)
        if status_code in (401, 403):
            raise TMSAuthError(safe_msg, status_code=status_code, response_body=safe_body)
        if status_code == 404:
            raise TMSNotFoundError(safe_msg, status_code=status_code, response_body=safe_body)
        raise TMSValidationError(safe_msg, status_code=status_code, response_body=safe_body)

    def _request_read(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        api_key: str | None = None,
        require_auth: bool = True,
    ) -> dict[str, Any]:
        resolved_key: str | None = None
        key_hash = "__unauthenticated__"
        if require_auth:
            resolved_key = self._resolve_api_key(api_key)
            key_hash = hash_api_key(resolved_key)

        transient_failures = 0
        rate_limit_failures = 0

        while True:
            if require_auth:
                self._limiter.acquire(key_hash)

            headers: dict[str, str] = {}
            if resolved_key is not None:
                headers["Authorization"] = f"Bearer {resolved_key}"

            try:
                response = self._http.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                    headers=headers,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                transient_failures += 1
                err_msg = self._secrets.scrub(f"{type(exc).__name__}: {exc}")
                logger.warning("Read %s %s transport failure (%s): %s", method, path, transient_failures, err_msg)
                if transient_failures > self._max_retries:
                    raise TMSTransportError(
                        f"Request {method} {path} failed after {transient_failures} attempts: {err_msg}"
                    ) from exc
                self._sleep_fn(self._compute_backoff(transient_failures))
                continue

            if 200 <= response.status_code < 300:
                return _parse_json_dict(response)

            if response.status_code == 429:
                rate_limit_failures += 1
                retry_delay = parse_retry_after(
                    response.headers.get("Retry-After"),
                    now_utc=self._limiter.wall_now(),
                )
                if retry_delay is None:
                    retry_delay = self._compute_backoff(rate_limit_failures)
                if require_auth:
                    self._limiter.record_retry_after(key_hash, retry_delay)
                if rate_limit_failures > self._max_rate_limit_retries:
                    raise TMSRateLimitError(
                        f"Rate limit (429) exceeded on {method} {path}",
                        status_code=429,
                        response_body=self._secrets.scrub(response.text[:500]),
                    )
                if not require_auth and retry_delay > 0:
                    self._sleep_fn(retry_delay)
                continue

            if response.status_code == 408 or 500 <= response.status_code < 600:
                transient_failures += 1
                safe_body = self._secrets.scrub(response.text[:500])
                logger.warning(
                    "Read %s %s transient HTTP %s (failure %s)",
                    method,
                    path,
                    response.status_code,
                    transient_failures,
                )
                if transient_failures > self._max_retries:
                    raise TMSServerError(
                        f"Server error HTTP {response.status_code} on {method} {path}",
                        status_code=response.status_code,
                        response_body=safe_body,
                    )
                self._sleep_fn(self._compute_backoff(transient_failures))
                continue

            safe_body = self._secrets.scrub(response.text[:500])
            self._raise_for_4xx(
                response.status_code,
                f"HTTP {response.status_code} on {method} {path}: {safe_body}",
                safe_body,
            )

    def _send_write_record(
        self,
        record: WriteRecord,
        *,
        api_key: str,
        key_hash: str,
    ) -> WriteResult:
        if self._pre_send_hook is not None:
            self._pre_send_hook(record)

        transient_failures = 0
        rate_limit_failures = 0
        body_bytes = record.request_body_json.encode("utf-8")

        while True:
            self._limiter.acquire(key_hash)
            record = self._store.increment_attempt(record.action_fingerprint)

            headers = {
                "Authorization": f"Bearer {api_key}",
                "Idempotency-Key": record.idempotency_key,
                "Content-Type": "application/json",
            }
            logger.debug(
                "Sending write action=%s awb=%s tenant=%s idempotency_key=%s attempt=%s",
                record.action_type,
                record.awb,
                record.tenant_key,
                record.idempotency_key,
                record.attempts_count,
            )

            try:
                response = self._http.post(
                    record.endpoint,
                    content=body_bytes,
                    headers=headers,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                transient_failures += 1
                err_msg = self._secrets.scrub(f"{type(exc).__name__}: {exc}")
                logger.warning(
                    "Write %s transport/timeout error (%s/%s) idempotency_key=%s: %s",
                    record.endpoint,
                    transient_failures,
                    self._max_retries + 1,
                    record.idempotency_key,
                    err_msg,
                )
                if transient_failures > self._max_retries:
                    self._store.mark_unknown(
                        record.action_fingerprint,
                        last_error=err_msg,
                        http_status=None,
                    )
                    raise TMSUnknownOutcomeError(
                        f"Write outcome unknown after lost/timed-out response: {err_msg}",
                        idempotency_key=record.idempotency_key,
                        action_fingerprint=record.action_fingerprint,
                        cause=TMSTransportError(err_msg),
                    ) from exc
                self._sleep_fn(self._compute_backoff(transient_failures))
                continue

            if 200 <= response.status_code < 300:
                data = _parse_json_dict(response)
                confirmed = self._store.mark_confirmed(
                    record.action_fingerprint,
                    http_status=response.status_code,
                    response_data=data,
                )
                return WriteResult(
                    idempotency_key=confirmed.idempotency_key,
                    action_fingerprint=confirmed.action_fingerprint,
                    status=confirmed.status,
                    http_status=confirmed.http_status,
                    data=data,
                    attempts_count=confirmed.attempts_count,
                    replayed_from_cache=False,
                )

            if response.status_code == 429:
                rate_limit_failures += 1
                retry_delay = parse_retry_after(
                    response.headers.get("Retry-After"),
                    now_utc=self._limiter.wall_now(),
                )
                if retry_delay is None:
                    retry_delay = self._compute_backoff(rate_limit_failures)
                self._limiter.record_retry_after(key_hash, retry_delay)
                if rate_limit_failures > self._max_rate_limit_retries:
                    err_msg = self._secrets.scrub(
                        f"HTTP 429 rate limit exceeded: {response.text[:300]}"
                    )
                    self._store.mark_unknown(
                        record.action_fingerprint,
                        last_error=err_msg,
                        http_status=429,
                    )
                    raise TMSUnknownOutcomeError(
                        f"Write outcome unknown due to repeated 429 rate limits: {err_msg}",
                        idempotency_key=record.idempotency_key,
                        action_fingerprint=record.action_fingerprint,
                        cause=TMSRateLimitError(err_msg, status_code=429),
                        status_code=429,
                    )
                continue

            if response.status_code == 408 or 500 <= response.status_code < 600:
                transient_failures += 1
                safe_body = self._secrets.scrub(response.text[:500])
                err_msg = f"HTTP {response.status_code}: {safe_body}"
                logger.warning(
                    "Write %s transient HTTP %s (%s/%s) idempotency_key=%s",
                    record.endpoint,
                    response.status_code,
                    transient_failures,
                    self._max_retries + 1,
                    record.idempotency_key,
                )
                if transient_failures > self._max_retries:
                    self._store.mark_unknown(
                        record.action_fingerprint,
                        last_error=err_msg,
                        http_status=response.status_code,
                    )
                    raise TMSUnknownOutcomeError(
                        f"Write outcome unknown after {err_msg}",
                        idempotency_key=record.idempotency_key,
                        action_fingerprint=record.action_fingerprint,
                        cause=TMSServerError(err_msg, status_code=response.status_code),
                        status_code=response.status_code,
                    )
                self._sleep_fn(self._compute_backoff(transient_failures))
                continue

            safe_body = self._secrets.scrub(response.text[:500])
            err_msg = f"HTTP {response.status_code}: {safe_body}"
            self._store.mark_failed_definite(
                record.action_fingerprint,
                http_status=response.status_code,
                last_error=err_msg,
            )
            self._raise_for_4xx(response.status_code, err_msg, safe_body)

    def _execute_write(
        self,
        *,
        awb: str,
        attempt_no: int,
        action_type: str,
        endpoint: str,
        body: dict[str, Any],
        api_key: str | None = None,
        tenant_id: str | None = None,
        resend_if_confirmed: bool = False,
    ) -> WriteResult:
        resolved_key = self._resolve_api_key(api_key)
        key_hash = hash_api_key(resolved_key)
        tenant_key = tenant_id.strip() if isinstance(tenant_id, str) and tenant_id.strip() else key_hash

        record = self._store.acquire_or_create_write(
            tenant_key=tenant_key,
            awb=awb,
            attempt_no=int(attempt_no),
            action_type=action_type,
            endpoint=endpoint,
            body=body,
        )

        if record.status == WriteStatus.CONFIRMED and not resend_if_confirmed:
            cached_data = json.loads(record.response_json) if record.response_json else {}
            return WriteResult(
                idempotency_key=record.idempotency_key,
                action_fingerprint=record.action_fingerprint,
                status=record.status,
                http_status=record.http_status,
                data=cached_data,
                attempts_count=record.attempts_count,
                replayed_from_cache=True,
            )

        if record.status == WriteStatus.FAILED_DEFINITE:
            self._raise_for_4xx(
                record.http_status or 400,
                record.last_error or "Write previously failed with deterministic 4xx",
                record.last_error or "",
            )

        return self._send_write_record(record, api_key=resolved_key, key_hash=key_hash)

    def resume_write(
        self,
        idempotency_key_or_fingerprint: str,
        *,
        api_key: str | None = None,
    ) -> WriteResult:
        """Resume a previously UNKNOWN or PENDING write with its saved Idempotency-Key."""
        record = self._store.get_write_record(idempotency_key_or_fingerprint)
        if record is None:
            raise TMSNotFoundError(
                f"No stored write record for '{idempotency_key_or_fingerprint}'"
            )

        if record.status == WriteStatus.CONFIRMED:
            cached_data = json.loads(record.response_json) if record.response_json else {}
            return WriteResult(
                idempotency_key=record.idempotency_key,
                action_fingerprint=record.action_fingerprint,
                status=record.status,
                http_status=record.http_status,
                data=cached_data,
                attempts_count=record.attempts_count,
                replayed_from_cache=True,
            )

        if record.status == WriteStatus.FAILED_DEFINITE:
            self._raise_for_4xx(
                record.http_status or 400,
                record.last_error or "Write previously failed with deterministic 4xx",
                record.last_error or "",
            )

        resolved_key = self._resolve_api_key(api_key)
        key_hash = hash_api_key(resolved_key)
        if record.tenant_key.startswith("sha256:") and record.tenant_key != key_hash:
            raise TMSValidationError(
                "Provided api_key does not match the tenant key hash for this write record"
            )
        return self._send_write_record(record, api_key=resolved_key, key_hash=key_hash)

    def get_write_record(self, idempotency_key_or_fingerprint: str) -> WriteRecord | None:
        return self._store.get_write_record(idempotency_key_or_fingerprint)

    def list_unknown_writes(self) -> list[WriteRecord]:
        return self._store.list_unknown_writes()

    # ------------------------------------------------------------------
    # Sandbox & Read Endpoints
    # ------------------------------------------------------------------

    def create_sandbox_tenant(self, name: str) -> dict[str, Any]:
        """POST /v1/sandbox/tenants (unauthenticated; never stores API key in SQLite)."""
        if not isinstance(name, str) or not name.strip():
            raise TMSValidationError("tenant name must be a non-empty string")
        data = self._request_read(
            "POST",
            "/v1/sandbox/tenants",
            json_body={"name": name.strip()},
            require_auth=False,
        )
        for key_field in ("api_key", "key", "token"):
            val = data.get(key_field)
            if isinstance(val, str) and val.strip():
                self._secrets.register(val.strip())
                install_log_redaction(self._secrets)
        return data

    def list_ndr(
        self,
        *,
        status: str | None = None,
        page: int = 1,
        per_page: int = 50,
        awb: str | None = None,
        api_key: str | None = None,
    ) -> NDRPage:
        """GET /v1/ndr with pagination and optional status or awb filter."""
        if status is not None and status not in VALID_NDR_STATUSES:
            raise TMSValidationError(
                f"Invalid NDR status '{status}': must be one of {sorted(VALID_NDR_STATUSES)}"
            )
        if page < 1:
            raise TMSValidationError("page must be >= 1")
        if per_page < 1:
            raise TMSValidationError("per_page must be >= 1")

        params: dict[str, Any] = {"page": int(page), "per_page": int(per_page)}
        if status is not None:
            params["status"] = status
        if awb is not None:
            params["awb"] = validate_awb(awb)

        raw = self._request_read("GET", "/v1/ndr", params=params, api_key=api_key)
        items = _extract_ndr_items(raw)
        next_page = raw.get("next_page")
        if next_page is not None and not isinstance(next_page, int):
            try:
                next_page = int(next_page)
            except (TypeError, ValueError) as exc:
                raise TMSError(f"Invalid next_page cursor in NDR response: {next_page!r}") from exc
        return NDRPage(
            items=items,
            page=raw.get("page", page),
            per_page=raw.get("per_page", per_page),
            next_page=next_page,
            raw=raw,
        )

    def iter_ndr(
        self,
        *,
        status: str | None = None,
        per_page: int = 50,
        awb: str | None = None,
        start_page: int = 1,
        api_key: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Iterate across all pages of GET /v1/ndr until next_page is None."""
        current_page: int | None = start_page
        seen_pages: set[int] = set()

        while current_page is not None:
            if current_page in seen_pages:
                raise TMSError(f"Pagination cycle detected on page {current_page}")
            seen_pages.add(current_page)

            page_obj = self.list_ndr(
                status=status,
                page=current_page,
                per_page=per_page,
                awb=awb,
                api_key=api_key,
            )
            for item in page_obj.items:
                yield item

            if page_obj.next_page is None:
                break
            if page_obj.next_page in seen_pages:
                raise TMSError(
                    f"Non-advancing NDR pagination cursor: next_page={page_obj.next_page}"
                )
            current_page = page_obj.next_page

    def list_all_ndr(
        self,
        *,
        status: str | None = None,
        per_page: int = 50,
        awb: str | None = None,
        start_page: int = 1,
        api_key: str | None = None,
    ) -> list[dict[str, Any]]:
        """Collect all NDR events across all pages until next_page is None."""
        return list(
            self.iter_ndr(
                status=status,
                per_page=per_page,
                awb=awb,
                start_page=start_page,
                api_key=api_key,
            )
        )

    def get_shipment(self, awb: str, *, api_key: str | None = None) -> dict[str, Any]:
        """GET /v1/shipments/{awb}."""
        cleaned_awb = validate_awb(awb)
        return self._request_read(
            "GET",
            f"/v1/shipments/{quote(cleaned_awb, safe='')}",
            api_key=api_key,
        )

    def check_pincode(self, pincode: str, *, api_key: str | None = None) -> dict[str, Any]:
        """GET /v1/pincodes/{pincode}."""
        cleaned_pin = validate_pincode(pincode)
        return self._request_read(
            "GET",
            f"/v1/pincodes/{quote(cleaned_pin, safe='')}",
            api_key=api_key,
        )

    # ------------------------------------------------------------------
    # Idempotent Write Endpoints
    # ------------------------------------------------------------------

    def reattempt(
        self,
        awb: str,
        date: str | date_type,
        slot: str,
        note: str = "",
        attempt_no: int = 1,
        *,
        api_key: str | None = None,
        tenant_id: str | None = None,
        resend_if_confirmed: bool = False,
    ) -> WriteResult:
        """POST /v1/shipments/{awb}/reattempt with IST date & slot validation."""
        cleaned_awb = validate_awb(awb)
        validated_date = validate_reattempt_date(date, now_utc=self._limiter.wall_now())
        validated_slot = validate_slot(slot)
        body = {
            "date": validated_date,
            "slot": validated_slot,
            "note": str(note),
        }
        return self._execute_write(
            awb=cleaned_awb,
            attempt_no=attempt_no,
            action_type="reattempt",
            endpoint=f"/v1/shipments/{quote(cleaned_awb, safe='')}/reattempt",
            body=body,
            api_key=api_key,
            tenant_id=tenant_id,
            resend_if_confirmed=resend_if_confirmed,
        )

    def update_address(
        self,
        awb: str,
        line1: str,
        landmark: str,
        city: str,
        pincode: str,
        attempt_no: int = 1,
        *,
        check_serviceability: bool = False,
        api_key: str | None = None,
        tenant_id: str | None = None,
        resend_if_confirmed: bool = False,
    ) -> WriteResult:
        """POST /v1/shipments/{awb}/address with optional pincode pre-check."""
        cleaned_awb = validate_awb(awb)
        if not isinstance(line1, str) or not line1.strip():
            raise TMSValidationError("line1 must be a non-empty string")
        if not isinstance(city, str) or not city.strip():
            raise TMSValidationError("city must be a non-empty string")
        cleaned_pin = validate_pincode(pincode)

        if check_serviceability:
            pin_info = self.check_pincode(cleaned_pin, api_key=api_key)
            if pin_info.get("serviceable") is False:
                raise TMSValidationError(f"Pincode {cleaned_pin} is not serviceable")

        body = {
            "line1": line1.strip(),
            "landmark": str(landmark).strip(),
            "city": city.strip(),
            "pincode": cleaned_pin,
        }
        return self._execute_write(
            awb=cleaned_awb,
            attempt_no=attempt_no,
            action_type="update_address",
            endpoint=f"/v1/shipments/{quote(cleaned_awb, safe='')}/address",
            body=body,
            api_key=api_key,
            tenant_id=tenant_id,
            resend_if_confirmed=resend_if_confirmed,
        )

    def switch_payment_mode(
        self,
        awb: str,
        mode: str = "prepaid",
        attempt_no: int = 1,
        *,
        api_key: str | None = None,
        tenant_id: str | None = None,
        resend_if_confirmed: bool = False,
    ) -> WriteResult:
        """POST /v1/shipments/{awb}/payment-mode."""
        cleaned_awb = validate_awb(awb)
        if mode != "prepaid":
            raise TMSValidationError(f"Invalid payment mode '{mode}': only 'prepaid' is supported")
        return self._execute_write(
            awb=cleaned_awb,
            attempt_no=attempt_no,
            action_type="switch_payment_mode",
            endpoint=f"/v1/shipments/{quote(cleaned_awb, safe='')}/payment-mode",
            body={"mode": mode},
            api_key=api_key,
            tenant_id=tenant_id,
            resend_if_confirmed=resend_if_confirmed,
        )

    def mark_rto(
        self,
        awb: str,
        reason: str,
        attempt_no: int = 1,
        *,
        api_key: str | None = None,
        tenant_id: str | None = None,
        resend_if_confirmed: bool = False,
    ) -> WriteResult:
        """POST /v1/shipments/{awb}/rto."""
        cleaned_awb = validate_awb(awb)
        if not isinstance(reason, str) or not reason.strip():
            raise TMSValidationError("reason must be a non-empty string")
        return self._execute_write(
            awb=cleaned_awb,
            attempt_no=attempt_no,
            action_type="mark_rto",
            endpoint=f"/v1/shipments/{quote(cleaned_awb, safe='')}/rto",
            body={"reason": reason.strip()},
            api_key=api_key,
            tenant_id=tenant_id,
            resend_if_confirmed=resend_if_confirmed,
        )

    def opt_out(
        self,
        awb: str,
        attempt_no: int = 1,
        *,
        api_key: str | None = None,
        tenant_id: str | None = None,
        resend_if_confirmed: bool = False,
    ) -> WriteResult:
        """POST /v1/shipments/{awb}/opt-out."""
        cleaned_awb = validate_awb(awb)
        return self._execute_write(
            awb=cleaned_awb,
            attempt_no=attempt_no,
            action_type="opt_out",
            endpoint=f"/v1/shipments/{quote(cleaned_awb, safe='')}/opt-out",
            body={},
            api_key=api_key,
            tenant_id=tenant_id,
            resend_if_confirmed=resend_if_confirmed,
        )

    def register_webhook(
        self,
        url: str,
        attempt_no: int = 0,
        *,
        api_key: str | None = None,
        tenant_id: str | None = None,
        resend_if_confirmed: bool = False,
    ) -> WriteResult:
        """POST /v1/webhooks."""
        if not isinstance(url, str) or not (
            url.strip().startswith("https://") or url.strip().startswith("http://")
        ):
            raise TMSValidationError("webhook url must start with http:// or https://")
        return self._execute_write(
            awb="__webhook__",
            attempt_no=attempt_no,
            action_type="register_webhook",
            endpoint="/v1/webhooks",
            body={"url": url.strip()},
            api_key=api_key,
            tenant_id=tenant_id,
            resend_if_confirmed=resend_if_confirmed,
        )

    def create_sandbox_ndr(
        self,
        reason_code: str,
        language: str,
        customer_name: str,
        attempt_no: int = 0,
        *,
        api_key: str | None = None,
        tenant_id: str | None = None,
        resend_if_confirmed: bool = False,
    ) -> WriteResult:
        """POST /v1/sandbox/ndr."""
        if not isinstance(reason_code, str) or not reason_code.strip():
            raise TMSValidationError("reason_code must be a non-empty string")
        if not isinstance(language, str) or not language.strip():
            raise TMSValidationError("language must be a non-empty string")
        if not isinstance(customer_name, str) or not customer_name.strip():
            raise TMSValidationError("customer_name must be a non-empty string")
        return self._execute_write(
            awb="__sandbox_ndr__",
            attempt_no=attempt_no,
            action_type="create_sandbox_ndr",
            endpoint="/v1/sandbox/ndr",
            body={
                "reason_code": reason_code.strip(),
                "language": language.strip(),
                "customer_name": customer_name.strip(),
            },
            api_key=api_key,
            tenant_id=tenant_id,
            resend_if_confirmed=resend_if_confirmed,
        )
