"""FastAPI application exposing eval hooks gated by EVAL_HOOKS_ENABLED."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import os
import threading
import time
from typing import Any

from fastapi import Depends, FastAPI, Form, Header, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel

from .engine import (
    MAX_MESSAGE_LENGTH,
    ConversationEngine,
    ConversationNotFoundError,
    MessageTooLongError,
    MissingSessionKeyError,
    OptedOutCustomerError,
)
from .ops_dashboard import format_ist_ts, render_ops_dashboard_html, render_ops_login_html
from .outreach import trigger_voice_reminder
from .storage import AgentStore
from .voice import (
    TelnyxVoiceClient,
    TelnyxVoiceError,
    decode_client_state,
    is_voice_enabled,
    verify_telnyx_signature_with_reason,
)
from .web_chat import render_web_chat_html

logger = logging.getLogger("ndr_agent.app")


def is_eval_hooks_enabled() -> bool:
    val = os.environ.get("EVAL_HOOKS_ENABLED", "").strip().lower()
    return val in {"1", "true", "yes", "on"}


class StartConversationRequest(BaseModel):
    awb: str
    tms_api_key: str


class SendMessageRequest(BaseModel):
    text: str


class WebChatMessageRequest(BaseModel):
    text: str
    client_msg_id: str | None = None


class OpsMessageRequest(BaseModel):
    text: str


def create_app(
    *,
    engine: ConversationEngine,
    store: AgentStore,
    eval_hooks_enabled: bool | None = None,
    ops_password: str | None = None,
    voice_client: TelnyxVoiceClient | None = None,
    voice_enabled: bool | None = None,
    telnyx_public_key: str | None = None,
) -> FastAPI:
    """Create the FastAPI app with /api/eval/* endpoints gated by EVAL_HOOKS_ENABLED."""
    app = FastAPI(title="Dellivery NDR Rescue Agent (CUSTOMER_NOT_REACHABLE)")
    basic_security = HTTPBasic(auto_error=False)
    auth_lock = threading.Lock()
    failed_attempts: dict[str, list[float]] = {}
    _AUTH_WINDOW_SEC = 300.0
    _AUTH_MAX_FAILS = 5
    _COOKIE_TTL_SEC = 28800

    def _client_ip(request: Request) -> str:
        fwd = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if fwd:
            return fwd
        return request.client.host if request.client else "unknown"

    def _expected_ops_password() -> str:
        return ops_password if ops_password is not None else os.environ.get("OPS_PASSWORD", "")

    def _sign_session_cookie(expected: str, now_ts: float | None = None) -> str:
        exp = int((now_ts if now_ts is not None else time.time()) + _COOKIE_TTL_SEC)
        secret = hashlib.sha256(f"ops-cookie-v1:{expected}".encode("utf-8")).digest()
        sig = hmac.new(secret, str(exp).encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{exp}:{sig}"

    def _verify_session_cookie(token: str | None, expected: str) -> bool:
        if not token or ":" not in token or not expected:
            return False
        exp_str, sig = token.split(":", 1)
        try:
            exp = int(exp_str)
        except ValueError:
            return False
        if time.time() >= exp:
            return False
        secret = hashlib.sha256(f"ops-cookie-v1:{expected}".encode("utf-8")).digest()
        expected_sig = hmac.new(secret, str(exp).encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected_sig)

    def _is_rate_limited(ip: str) -> int:
        now = time.time()
        with auth_lock:
            recent = [t for t in failed_attempts.get(ip, []) if now - t < _AUTH_WINDOW_SEC]
            failed_attempts[ip] = recent
            if len(recent) >= _AUTH_MAX_FAILS:
                retry_after = max(1, int(_AUTH_WINDOW_SEC - (now - recent[0])))
                return retry_after
        return 0

    def _record_auth_failure(ip: str) -> None:
        now = time.time()
        with auth_lock:
            recent = [t for t in failed_attempts.get(ip, []) if now - t < _AUTH_WINDOW_SEC]
            recent.append(now)
            failed_attempts[ip] = recent

    def _clear_auth_failures(ip: str) -> None:
        with auth_lock:
            failed_attempts.pop(ip, None)

    @app.get("/", response_class=HTMLResponse)
    def home_page() -> HTMLResponse:
        return HTMLResponse(
            content="""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Dellivery NDR Rescue Agent</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 32px 16px; }
    .card { max-width: 680px; margin: 0 auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 28px; box-shadow: 0 2px 10px rgba(15,23,42,0.05); }
    h1 { margin: 0 0 8px; font-size: 22px; }
    p { color: #334155; line-height: 1.55; }
    .links { display: flex; gap: 12px; flex-wrap: wrap; margin: 18px 0; }
    .btn { display: inline-block; padding: 9px 16px; border-radius: 8px; text-decoration: none; font-weight: 600; font-size: 14px; background: #0f766e; color: #fff; }
    .btn.sec { background: #e2e8f0; color: #0f172a; }
    code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 13px; }
    ol { color: #334155; line-height: 1.65; padding-left: 20px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Dellivery NDR Rescue Agent</h1>
    <p>Automated multilingual chat agent and ops dashboard that rescues failed Cash-on-Delivery (NDR) shipments in English, Hindi, Hinglish, and Tamil before they return to origin (RTO).</p>
    <div class="links">
      <a class="btn" href="/ops">Open Ops Dashboard (/ops)</a>
      <a class="btn sec" href="/health">Health Check (/health)</a>
    </div>
    <h2>How to get a customer chat link</h2>
    <ol>
      <li><strong>Automatic outreach:</strong> When <code>AUTO_OUTREACH=true</code> is enabled, new open NDRs automatically receive a unique <code>/c/&lt;chat_token&gt;</code> link.</li>
      <li><strong>Manual / eval start:</strong> With <code>EVAL_HOOKS_ENABLED=true</code>, call <code>POST /api/eval/conversations</code> with <code>{"awb": "...", "tms_api_key": "..."}</code>, then fetch the link via <code>GET /api/ops/shipments/{awb}/chat-link</code> (using <code>OPS_PASSWORD</code>) or open it from the <code>/ops</code> drawer.</li>
    </ol>
  </div>
</body>
</html>"""
        )

    @app.api_route("/health", methods=["GET", "HEAD"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    def require_ops_auth(
        request: Request,
        credentials: HTTPBasicCredentials | None = Depends(basic_security),
        x_ops_password: str | None = Header(default=None, alias="X-Ops-Password"),
    ) -> None:
        expected = _expected_ops_password()
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OPS_PASSWORD is not configured",
            )
        ip = _client_ip(request)
        if _verify_session_cookie(request.cookies.get("ops_session"), expected):
            return

        retry_after = _is_rate_limited(ip)
        if retry_after > 0:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed login attempts. Try again later.",
                headers={"Retry-After": str(retry_after)},
            )

        provided: str | None = None
        if credentials is not None:
            provided = credentials.password
        elif x_ops_password is not None:
            provided = x_ops_password
        else:
            auth_header = request.headers.get("Authorization", "")
            if auth_header.lower().startswith("bearer "):
                provided = auth_header[7:].strip()

        if not provided or not hmac.compare_digest(provided, expected):
            if provided is not None:
                _record_auth_failure(ip)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid ops password",
                headers={"WWW-Authenticate": "Basic"},
            )
        _clear_auth_failures(ip)

    def _check_eval_enabled() -> None:
        enabled = is_eval_hooks_enabled() if eval_hooks_enabled is None else eval_hooks_enabled
        if not enabled:
            raise HTTPException(status_code=404, detail="Eval hooks are disabled")

    @app.post("/api/eval/conversations")
    def eval_start_conversation(req: StartConversationRequest) -> dict[str, Any]:
        _check_eval_enabled()
        try:
            return engine.start_conversation(awb=req.awb, tms_api_key=req.tms_api_key)
        except OptedOutCustomerError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/api/eval/conversations/{conversation_id}/messages")
    def eval_send_message(conversation_id: str, req: SendMessageRequest) -> dict[str, Any]:
        _check_eval_enabled()
        try:
            return engine.handle_message(conversation_id=conversation_id, text=req.text)
        except ConversationNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except MissingSessionKeyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/shipments/{awb}/timeline", dependencies=[Depends(require_ops_auth)])
    def get_shipment_timeline(awb: str) -> dict[str, Any]:
        events = store.get_shipment_timeline(awb)
        return {
            "awb": awb,
            "events": [
                {
                    "id": e.id,
                    "conversation_id": e.conversation_id,
                    "event_type": e.event_type,
                    "details": e.details,
                    "created_at": e.created_at,
                }
                for e in events
            ],
        }

    @app.get("/api/ops/shipments/{awb}/chat-link", dependencies=[Depends(require_ops_auth)])
    def get_ops_chat_link(awb: str) -> dict[str, Any]:
        conv = store.get_latest_conversation_by_awb(awb)
        if conv is None or not conv.chat_token:
            raise HTTPException(status_code=404, detail="No conversation found for AWB")
        return {
            "awb": conv.awb,
            "conversation_id": conv.conversation_id,
            "chat_url": f"/c/{conv.chat_token}",
        }

    @app.post("/api/ops/conversations/{conversation_id}/takeover", dependencies=[Depends(require_ops_auth)])
    def ops_takeover(conversation_id: str) -> dict[str, Any]:
        conv = store.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        store.update_conversation(conversation_id, human_takeover=True)
        store.add_shipment_event(conv.awb, "human_takeover_started", {}, conversation_id=conversation_id)
        return {"conversation_id": conversation_id, "human_takeover": True}

    @app.post("/api/ops/conversations/{conversation_id}/release", dependencies=[Depends(require_ops_auth)])
    def ops_release(conversation_id: str) -> dict[str, Any]:
        conv = store.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        store.update_conversation(conversation_id, human_takeover=False)
        store.add_shipment_event(conv.awb, "human_takeover_released", {}, conversation_id=conversation_id)
        return {"conversation_id": conversation_id, "human_takeover": False}

    @app.post("/api/ops/conversations/{conversation_id}/messages", dependencies=[Depends(require_ops_auth)])
    def ops_send_message(conversation_id: str, req: OpsMessageRequest) -> dict[str, Any]:
        conv = store.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        cleaned = req.text.strip()
        if not cleaned or len(cleaned) > MAX_MESSAGE_LENGTH:
            raise HTTPException(status_code=400, detail="Invalid message length")
        if not conv.human_takeover:
            store.update_conversation(conversation_id, human_takeover=True)
        store.add_message(conversation_id, "ops", cleaned)
        store.add_shipment_event(conv.awb, "ops_message_sent", {}, conversation_id=conversation_id)
        return {"conversation_id": conversation_id, "human_takeover": True, "messages": [{"role": "ops", "content": cleaned}]}

    @app.get("/api/ops/conversations/{conversation_id}/live", dependencies=[Depends(require_ops_auth)])
    def ops_conversation_live(conversation_id: str) -> dict[str, Any]:
        conv = store.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        messages = store.list_messages(conversation_id)
        timeline = store.get_shipment_timeline(conv.awb)
        return {
            "conversation_id": conv.conversation_id,
            "awb": conv.awb,
            "state": conv.state,
            "reason_code": conv.reason_code,
            "language": conv.language,
            "needs_ops": conv.needs_ops,
            "human_takeover": conv.human_takeover,
            "messages": messages,
            "timeline": [
                {
                    "id": e.id,
                    "event_type": e.event_type,
                    "details": e.details,
                    "created_at_ist": format_ist_ts(e.created_at),
                }
                for e in timeline
            ],
        }

    @app.get("/api/ops/dashboard", dependencies=[Depends(require_ops_auth)])
    def ops_dashboard_data(
        filter: str = "needs_attention",
        state: str | None = None,
        reason_code: str | None = None,
        language: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        convs = store.list_conversations(
            filter_mode=filter,
            state=state,
            reason_code=reason_code,
            language=language,
            search=search,
        )
        return {
            "metrics": store.get_ops_metrics(),
            "conversations": [
                {
                    "conversation_id": c.conversation_id,
                    "awb": c.awb,
                    "attempt_no": c.attempt_no,
                    "state": c.state,
                    "language": c.language,
                    "reason_code": c.reason_code,
                    "needs_ops": c.needs_ops,
                    "human_takeover": c.human_takeover,
                    "ndr_attempted_at": c.ndr_attempted_at,
                    "created_at": c.created_at,
                    "updated_at": c.updated_at,
                }
                for c in convs
            ],
        }

    @app.get("/ops", response_class=HTMLResponse)
    def ops_dashboard_page(
        request: Request,
        filter: str = "needs_attention",
        state: str | None = None,
        reason_code: str | None = None,
        language: str | None = None,
        search: str | None = None,
        cid: str | None = None,
    ) -> HTMLResponse:
        expected = _expected_ops_password()
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OPS_PASSWORD is not configured",
            )
        if not _verify_session_cookie(request.cookies.get("ops_session"), expected):
            return HTMLResponse(content=render_ops_login_html(), status_code=401)

        convs = store.list_conversations(
            filter_mode=filter,
            state=state,
            reason_code=reason_code,
            language=language,
            search=search,
        )
        selected = store.get_conversation(cid) if cid else (convs[0] if convs else None)
        msgs = store.list_messages(selected.conversation_id) if selected else []
        timeline = store.get_shipment_timeline(selected.awb) if selected else []
        return HTMLResponse(
            content=render_ops_dashboard_html(
                metrics=store.get_ops_metrics(),
                conversations=convs,
                selected_conv=selected,
                messages=msgs,
                timeline=timeline,
                filter_mode=filter,
                reason_code=reason_code or "",
                language=language or "",
                search=search or "",
                open_drawer=bool(cid),
            )
        )

    @app.post("/ops/login", response_class=HTMLResponse)
    def ops_login_submit(request: Request, password: str = Form(default="")) -> HTMLResponse:
        expected = _expected_ops_password()
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OPS_PASSWORD is not configured",
            )
        ip = _client_ip(request)
        retry_after = _is_rate_limited(ip)
        if retry_after > 0:
            return HTMLResponse(
                content=render_ops_login_html(error="Too many wrong password attempts. Please try again later."),
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )
        if not password or not hmac.compare_digest(password, expected):
            _record_auth_failure(ip)
            return HTMLResponse(
                content=render_ops_login_html(error="Invalid password."),
                status_code=401,
            )
        _clear_auth_failures(ip)
        resp = RedirectResponse(url="/ops", status_code=303)
        resp.set_cookie(
            key="ops_session",
            value=_sign_session_cookie(expected),
            max_age=_COOKIE_TTL_SEC,
            httponly=True,
            secure=True,
            samesite="strict",
            path="/",
        )
        return resp

    @app.post("/ops/logout")
    def ops_logout() -> RedirectResponse:
        resp = RedirectResponse(url="/ops", status_code=303)
        resp.delete_cookie(key="ops_session", path="/")
        return resp

    @app.get("/c/{chat_token}", response_class=HTMLResponse)
    def web_chat_page(chat_token: str) -> HTMLResponse:
        conv = store.get_conversation_by_token(chat_token)
        if conv is None:
            raise HTTPException(status_code=404, detail="Chat link not found")
        return HTMLResponse(
            content=render_web_chat_html(
                awb=conv.awb,
                chat_token=chat_token,
                max_length=MAX_MESSAGE_LENGTH,
            )
        )

    @app.get("/c/{chat_token}/messages")
    def web_chat_messages(chat_token: str) -> dict[str, Any]:
        conv = store.get_conversation_by_token(chat_token)
        if conv is None:
            raise HTTPException(status_code=404, detail="Chat link not found")
        return {
            "awb": conv.awb,
            "state": conv.state,
            "human_takeover": conv.human_takeover,
            "messages": store.list_messages(conv.conversation_id),
        }

    @app.post("/c/{chat_token}/messages")
    def web_chat_send_message(chat_token: str, req: WebChatMessageRequest) -> dict[str, Any]:
        conv = store.get_conversation_by_token(chat_token)
        if conv is None:
            raise HTTPException(status_code=404, detail="Chat link not found")
        if not req.text.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        try:
            return engine.handle_message(
                conversation_id=conv.conversation_id,
                text=req.text,
                client_msg_id=req.client_msg_id,
            )
        except MessageTooLongError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except MissingSessionKeyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/ops/shipments/{awb}/voice-call", dependencies=[Depends(require_ops_auth)])
    def ops_trigger_voice_call(awb: str) -> dict[str, Any]:
        enabled = is_voice_enabled() if voice_enabled is None else voice_enabled
        if not enabled:
            raise HTTPException(status_code=409, detail="VOICE_ENABLED is off")
        if voice_client is None:
            raise HTTPException(status_code=503, detail="Voice client is not configured")
        conv = store.get_latest_conversation_by_awb(awb)
        if conv is None:
            raise HTTPException(status_code=404, detail="No conversation found for AWB")
        ok, reason = trigger_voice_reminder(
            store=store,
            voice_client=voice_client,
            conv=conv,
            now_iso=datetime.now(timezone.utc).isoformat(),
        )
        if not ok:
            status_code = 502 if reason.startswith("Voice call failed:") else 409
            raise HTTPException(status_code=status_code, detail=reason)
        return {"awb": conv.awb, "attempt_no": conv.attempt_no, "status": "initiated"}

    @app.post("/telnyx/webhook")
    async def telnyx_webhook(request: Request) -> dict[str, str]:
        raw_body = await request.body()
        pub_key = (
            telnyx_public_key
            if telnyx_public_key is not None
            else os.environ.get("TELNYX_PUBLIC_KEY", "")
        ).strip()
        if not pub_key:
            logger.warning("Telnyx webhook rejected: reason=missing_public_key decoded_key_len=None")
            raise HTTPException(status_code=503, detail="TELNYX_PUBLIC_KEY is not configured")
        ok, reason, decoded_len = verify_telnyx_signature_with_reason(
            raw_body=raw_body,
            signature_b64=request.headers.get("telnyx-signature-ed25519"),
            timestamp_str=request.headers.get("telnyx-timestamp"),
            public_key_b64=pub_key,
        )
        if not ok:
            logger.warning("Telnyx webhook rejected: reason=%s decoded_key_len=%s", reason, decoded_len)
            raise HTTPException(status_code=403, detail="Invalid Telnyx webhook signature")

        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

        data = body.get("data") or {}
        event_id = str(data.get("id") or "").strip() or None
        event_type = str(data.get("event_type") or "").strip()
        payload = data.get("payload") or {}
        call_control_id = str(payload.get("call_control_id") or "").strip() or None

        if not event_type:
            return {"status": "ignored"}

        if not store.claim_telnyx_webhook_event(
            event_id=event_id,
            call_control_id=call_control_id,
            event_type=event_type,
        ):
            return {"status": "duplicate_ignored"}

        meta = decode_client_state(payload.get("client_state"))
        awb = str(meta.get("awb") or "").strip() or None
        cid = str(meta.get("cid") or "").strip() or None
        lang = str(meta.get("lang") or "en").strip() or "en"

        if event_type == "call.answered" and call_control_id and voice_client is not None:
            try:
                voice_client.speak_reminder(call_control_id=call_control_id, language=lang)
            except TelnyxVoiceError:
                if awb:
                    store.add_shipment_event(awb, "voice_speak_failed", {"language": lang}, conversation_id=cid)
                return {"status": "speak_failed"}
            if awb:
                store.add_shipment_event(awb, "voice_call_answered", {"language": lang}, conversation_id=cid)
        elif event_type == "call.speak.ended" and call_control_id and voice_client is not None:
            try:
                voice_client.hangup(call_control_id=call_control_id)
            except TelnyxVoiceError:
                pass
            if awb:
                store.add_shipment_event(awb, "voice_call_completed", {"language": lang}, conversation_id=cid)
        elif event_type == "call.hangup" and awb:
            store.add_shipment_event(awb, "voice_call_ended", {"language": lang}, conversation_id=cid)

        return {"status": "ok"}

    return app


def create_default_app() -> FastAPI:
    """Build the FastAPI app from environment variables / .env."""
    from dotenv import load_dotenv

    from dellivery_tms.client import TMSClient
    from .llm import GeminiExtractor
    from .outreach import OutreachWorker, is_auto_outreach_enabled
    from .storage import create_agent_store

    load_dotenv(os.path.join(os.getcwd(), ".env"))
    base_url = os.environ.get("TMS_BASE_URL", "https://d2fx6o52qv8n2b.cloudfront.net")
    db_path = os.environ.get("NDR_DB_PATH", "dellivery_tms.db")
    database_url = os.environ.get("DATABASE_URL")
    tms_client = TMSClient(base_url=base_url, db_path=db_path, database_url=database_url)
    store = create_agent_store(db_path=db_path, database_url=database_url)
    llm = GeminiExtractor()
    engine = ConversationEngine(tms_client=tms_client, store=store, llm=llm)
    voice_client = TelnyxVoiceClient()
    app = create_app(engine=engine, store=store, voice_client=voice_client)
    outreach_worker = OutreachWorker(tms_client=tms_client, store=store, voice_client=voice_client)

    @app.on_event("startup")
    def _startup() -> None:
        if is_auto_outreach_enabled():
            outreach_worker.start()

    @app.on_event("shutdown")
    def _shutdown() -> None:
        outreach_worker.stop()
        voice_client.close()
        llm.close()
        tms_client.close()
        store.close()

    return app
