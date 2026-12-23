"""In-process Fake Dellivery TMS HTTP server for offline tests."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse


@dataclass
class FaultRule:
    kind: str  # "status", "rate_limit", "hang", "drop_after_commit"
    status: int = 500
    retry_after: str | None = None
    delay_seconds: float = 0.0
    body: dict[str, Any] | None = None


@dataclass(frozen=True)
class RecordedRequest:
    method: str
    path: str
    query: dict[str, list[str]]
    authorization: str | None
    idempotency_key: str | None
    body: dict[str, Any] | None
    raw_body: str


class FakeTMSServer:
    """Thread-safe local fake TMS server bound to 127.0.0.1:0."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: list[RecordedRequest] = []
        self.faults: dict[tuple[str, str], deque[FaultRule]] = defaultdict(deque)
        self.idempotency_cache: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
        self.on_request_callback: Callable[[str, str, dict[str, str], str], None] | None = None

        self.tenants: list[dict[str, Any]] = []
        self.ndr_items: list[dict[str, Any]] = [
            {
                "ndr_id": f"NDRFAKE{i:05d}",
                "awb": f"DLVFAKE{1000 + i}",
                "status": "open" if i % 2 == 0 else "closed",
                "attempt_no": 1,
                "reason_code": "CUSTOMER_NOT_REACHABLE",
            }
            for i in range(1, 8)
        ]
        self.forced_next_page_cycle: dict[int, int] = {}
        self.pincodes: dict[str, dict[str, Any]] = {
            "560001": {"pincode": "560001", "valid": True, "serviceable": True, "city": "Bengaluru"},
            "999999": {"pincode": "999999", "valid": True, "serviceable": False, "city": "Nowhere"},
        }
        self.shipments: dict[str, dict[str, Any]] = {}
        self.webhooks: list[dict[str, Any]] = []
        self.sandbox_ndrs: list[dict[str, Any]] = []

        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _read_body_bytes(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0") or "0")
                return self.rfile.read(length) if length > 0 else b""

            def _send_json(
                self,
                status_code: int,
                payload: dict[str, Any],
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                try:
                    self.wfile.write(raw)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    self.close_connection = True

            def _drop_tcp_connection(self) -> None:
                self.close_connection = True
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    self.connection.close()
                except OSError:
                    pass

            def _handle(self, method: str) -> None:
                parsed = urlparse(self.path)
                path = parsed.path
                query = parse_qs(parsed.query)
                raw_bytes = self._read_body_bytes()
                raw_text = raw_bytes.decode("utf-8", errors="replace")
                parsed_body: dict[str, Any] | None = None
                if raw_text:
                    try:
                        val = json.loads(raw_text)
                        if isinstance(val, dict):
                            parsed_body = val
                    except ValueError:
                        parsed_body = None

                auth_header = self.headers.get("Authorization")
                idem_key = self.headers.get("Idempotency-Key")
                headers_lower = {k.lower(): v for k, v in self.headers.items()}

                with parent._lock:
                    parent.requests.append(
                        RecordedRequest(
                            method=method,
                            path=path,
                            query=query,
                            authorization=auth_header,
                            idempotency_key=idem_key,
                            body=parsed_body,
                            raw_body=raw_text,
                        )
                    )
                    cb = parent.on_request_callback

                if cb is not None:
                    cb(method, path, headers_lower, raw_text)

                fault = parent._pop_fault(method, path)
                if fault is not None:
                    if fault.kind == "status":
                        self._send_json(
                            fault.status,
                            fault.body or {"error": f"injected {fault.status}"},
                        )
                        return
                    if fault.kind == "rate_limit":
                        extra = {"Retry-After": fault.retry_after} if fault.retry_after is not None else None
                        self._send_json(
                            429,
                            fault.body or {"error": "rate_limited"},
                            extra_headers=extra,
                        )
                        return
                    if fault.kind == "hang":
                        time.sleep(fault.delay_seconds)
                        # If drop_after_commit wasn't requested, continue to normal handling
                        # after delay (by which time client may have timed out).

                # Unauthenticated endpoint
                if method == "POST" and path == "/v1/sandbox/tenants":
                    name = (parsed_body or {}).get("name", "pilot")
                    with parent._lock:
                        idx = len(parent.tenants) + 1
                        tenant = {
                            "tenant_id": f"tenant_{idx}",
                            "name": name,
                            "api_key": f"dlv_sandbox_fake_key_{idx}",
                        }
                        parent.tenants.append(tenant)
                    self._send_json(201, tenant)
                    return

                # Authenticated endpoints
                if not auth_header or not auth_header.startswith("Bearer "):
                    self._send_json(401, {"error": "missing_or_invalid_bearer"})
                    return
                api_key = auth_header.split(" ", 1)[1].strip()

                if method == "GET" and path == "/v1/ndr":
                    status_filter = query.get("status", [None])[0]
                    awb_filter = query.get("awb", [None])[0]
                    page = int(query.get("page", ["1"])[0])
                    per_page = int(query.get("per_page", ["50"])[0])
                    with parent._lock:
                        items = list(parent.ndr_items)
                        cycle_target = parent.forced_next_page_cycle.get(page)
                    if status_filter is not None:
                        items = [x for x in items if x.get("status") == status_filter]
                    if awb_filter is not None:
                        items = [x for x in items if x.get("awb") == awb_filter]
                    start = (page - 1) * per_page
                    end = start + per_page
                    slice_items = items[start:end]
                    next_page: int | None = page + 1 if end < len(items) else None
                    if cycle_target is not None:
                        next_page = cycle_target
                    self._send_json(
                        200,
                        {
                            "items": slice_items,
                            "page": page,
                            "per_page": per_page,
                            "next_page": next_page,
                            "total": len(items),
                        },
                    )
                    return

                if method == "GET" and path.startswith("/v1/shipments/"):
                    awb = unquote(path.split("/v1/shipments/", 1)[1])
                    if awb == "MISSING":
                        self._send_json(404, {"error": "not_found"})
                        return
                    with parent._lock:
                        state = parent._get_or_init_shipment(awb)
                    self._send_json(200, state)
                    return

                if method == "GET" and path.startswith("/v1/pincodes/"):
                    pin = unquote(path.split("/v1/pincodes/", 1)[1])
                    with parent._lock:
                        info = parent.pincodes.get(
                            pin,
                            {"pincode": pin, "valid": True, "serviceable": True, "city": "Unknown"},
                        )
                    self._send_json(200, info)
                    return

                # Write endpoints
                if method == "POST":
                    status_code, resp_payload = parent._execute_idempotent_post(
                        api_key=api_key,
                        idempotency_key=idem_key,
                        path=path,
                        body=parsed_body or {},
                    )
                    if fault is not None and fault.kind == "drop_after_commit":
                        self._drop_tcp_connection()
                        return
                    self._send_json(status_code, resp_payload)
                    return

                self._send_json(404, {"error": "unknown_route"})

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def start(self) -> FakeTMSServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)

    def __enter__(self) -> FakeTMSServer:
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def _pop_fault(self, method: str, path: str) -> FaultRule | None:
        with self._lock:
            queue = self.faults.get((method.upper(), path))
            if queue:
                return queue.popleft()
            return None

    def fail_next(
        self,
        method: str,
        path: str,
        *,
        status: int = 500,
        count: int = 1,
        body: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            q = self.faults[(method.upper(), path)]
            for _ in range(count):
                q.append(FaultRule(kind="status", status=status, body=body))

    def rate_limit_next(
        self,
        method: str,
        path: str,
        *,
        retry_after: str | None = "1",
        count: int = 1,
    ) -> None:
        with self._lock:
            q = self.faults[(method.upper(), path)]
            for _ in range(count):
                q.append(FaultRule(kind="rate_limit", status=429, retry_after=retry_after))

    def hang_next(
        self,
        method: str,
        path: str,
        *,
        delay_seconds: float = 0.5,
        count: int = 1,
    ) -> None:
        with self._lock:
            q = self.faults[(method.upper(), path)]
            for _ in range(count):
                q.append(FaultRule(kind="hang", delay_seconds=delay_seconds))

    def drop_after_commit_next(self, method: str, path: str, *, count: int = 1) -> None:
        with self._lock:
            q = self.faults[(method.upper(), path)]
            for _ in range(count):
                q.append(FaultRule(kind="drop_after_commit"))

    def _get_or_init_shipment(self, awb: str) -> dict[str, Any]:
        if awb not in self.shipments:
            self.shipments[awb] = {
                "awb": awb,
                "status": "NDR_OPEN",
                "reattempt_count": 0,
                "reattempts": [],
                "address": None,
                "payment_mode": "COD",
                "rto_reason": None,
                "opted_out": False,
                "timeline": [{"event": "NDR_CREATED", "at": datetime.now(timezone.utc).isoformat()}],
            }
        return self.shipments[awb]

    def reattempt_count(self, awb: str) -> int:
        with self._lock:
            return int(self.shipments.get(awb, {}).get("reattempt_count", 0))

    def _execute_idempotent_post(
        self,
        *,
        api_key: str,
        idempotency_key: str | None,
        path: str,
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if idempotency_key:
                cached = self.idempotency_cache.get((api_key, idempotency_key))
                if cached is not None:
                    return cached

            if path == "/v1/webhooks":
                url = body.get("url")
                if not url:
                    result = (422, {"error": "url_required"})
                else:
                    entry = {"id": f"wh_{len(self.webhooks) + 1}", "url": url}
                    self.webhooks.append(entry)
                    result = (201, entry)
            elif path == "/v1/sandbox/ndr":
                entry = {
                    "ndr_id": f"NDRSANDBOX{len(self.sandbox_ndrs) + 1:04d}",
                    "awb": f"DLVSB{len(self.sandbox_ndrs) + 1:04d}",
                    **body,
                }
                self.sandbox_ndrs.append(entry)
                result = (201, entry)
            elif path.startswith("/v1/shipments/"):
                rest = path.split("/v1/shipments/", 1)[1]
                parts = rest.split("/", 1)
                if len(parts) != 2:
                    result = (404, {"error": "unknown_shipment_action"})
                else:
                    awb, action = unquote(parts[0]), parts[1]
                    shipment = self._get_or_init_shipment(awb)
                    if action == "reattempt":
                        shipment["reattempt_count"] += 1
                        shipment["reattempts"].append(body)
                        shipment["status"] = "REATTEMPT_SCHEDULED"
                        shipment["timeline"].append({"event": "REATTEMPT_SCHEDULED", **body})
                        result = (
                            200,
                            {
                                "awb": awb,
                                "status": "REATTEMPT_SCHEDULED",
                                "reattempt_count": shipment["reattempt_count"],
                                "scheduled": body,
                            },
                        )
                    elif action == "address":
                        pin = body.get("pincode", "")
                        if pin == "999999":
                            result = (422, {"error": "unserviceable_pincode", "pincode": pin})
                        else:
                            shipment["address"] = body
                            result = (200, {"awb": awb, "status": "ADDRESS_UPDATED", "address": body})
                    elif action == "payment-mode":
                        shipment["payment_mode"] = body.get("mode", "prepaid")
                        result = (
                            200,
                            {
                                "awb": awb,
                                "payment_mode": shipment["payment_mode"],
                                "payment_link": f"https://pay.fake/{awb}",
                            },
                        )
                    elif action == "rto":
                        shipment["rto_reason"] = body.get("reason")
                        shipment["status"] = "RTO_INITIATED"
                        result = (200, {"awb": awb, "status": "RTO_INITIATED", "reason": shipment["rto_reason"]})
                    elif action == "opt-out":
                        shipment["opted_out"] = True
                        result = (200, {"awb": awb, "opted_out": True})
                    else:
                        result = (404, {"error": "unknown_action"})
            else:
                result = (404, {"error": "unknown_endpoint"})

            if idempotency_key:
                self.idempotency_cache[(api_key, idempotency_key)] = result
            return result
