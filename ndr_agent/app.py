"""FastAPI application exposing eval hooks gated by EVAL_HOOKS_ENABLED."""

from __future__ import annotations

import hmac
import os
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import HTMLResponse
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
from .storage import AgentStore
from .web_chat import render_web_chat_html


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
) -> FastAPI:
    """Create the FastAPI app with /api/eval/* endpoints gated by EVAL_HOOKS_ENABLED."""
    app = FastAPI(title="Dellivery NDR Rescue Agent (CUSTOMER_NOT_REACHABLE)")
    basic_security = HTTPBasic(auto_error=False)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    def require_ops_auth(
        request: Request,
        credentials: HTTPBasicCredentials | None = Depends(basic_security),
        x_ops_password: str | None = Header(default=None, alias="X-Ops-Password"),
    ) -> None:
        expected = ops_password if ops_password is not None else os.environ.get("OPS_PASSWORD", "")
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OPS_PASSWORD is not configured",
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
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid ops password",
                headers={"WWW-Authenticate": "Basic"},
            )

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
    app = create_app(engine=engine, store=store)
    outreach_worker = OutreachWorker(tms_client=tms_client, store=store)

    @app.on_event("startup")
    def _startup() -> None:
        if is_auto_outreach_enabled():
            outreach_worker.start()

    @app.on_event("shutdown")
    def _shutdown() -> None:
        outreach_worker.stop()
        llm.close()
        tms_client.close()
        store.close()

    return app
