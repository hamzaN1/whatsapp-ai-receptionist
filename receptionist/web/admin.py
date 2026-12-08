"""Staff dashboard: conversations, tool traces, handoffs, appointments, leads, playground."""

from __future__ import annotations

import json
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.templating import Jinja2Templates
from sqlmodel import col, func, select

from ..container import Container
from ..models import (
    Appointment,
    AppointmentStatus,
    Conversation,
    ConversationStatus,
    Lead,
    Message,
    ToolCallLog,
)

security = HTTPBasic()
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


def require_admin(request: Request, creds: Annotated[HTTPBasicCredentials, Depends(security)]):
    settings = request.app.state.container.settings
    ok_user = secrets.compare_digest(creds.username.encode(), settings.admin_username.encode())
    ok_pass = secrets.compare_digest(creds.password.encode(), settings.admin_password.encode())
    if not (ok_user and ok_pass):
        raise HTTPException(401, "Unauthorized", headers={"WWW-Authenticate": "Basic"})


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)], include_in_schema=False)


def _c(request: Request) -> Container:
    return request.app.state.container


def _local(dt: datetime | None, request: Request) -> str:
    if dt is None:
        return ""
    tz = _c(request).clinic.tz
    return dt.replace(tzinfo=UTC).astimezone(tz).strftime("%d %b %H:%M")


def _render(request: Request, name: str, **ctx) -> HTMLResponse:
    container = _c(request)
    return templates.TemplateResponse(
        request,
        name,
        {"clinic": container.clinic, "local": lambda dt: _local(dt, request), **ctx},
    )


@router.get("", response_class=HTMLResponse)
def dashboard(request: Request):
    c = _c(request)
    now = c.scheduler.now()
    with c.sessions() as s:
        stats = {
            "conversations": s.exec(select(func.count()).select_from(Conversation)).one(),
            "handoffs": s.exec(
                select(func.count()).where(Conversation.status == ConversationStatus.HANDOFF)
            ).one(),
            "upcoming": s.exec(
                select(func.count()).where(
                    Appointment.status == AppointmentStatus.BOOKED, Appointment.start_at >= now
                )
            ).one(),
            "leads": s.exec(select(func.count()).select_from(Lead)).one(),
        }
        conversations = list(
            s.exec(select(Conversation).order_by(col(Conversation.updated_at).desc()).limit(50))
        )
        last = {}
        for conv in conversations:
            m = s.exec(
                select(Message)
                .where(Message.conversation_id == conv.id)
                .order_by(col(Message.id).desc())
            ).first()
            last[conv.id] = m
    return _render(request, "dashboard.html", stats=stats, conversations=conversations, last=last)


@router.get("/conversations/{conversation_id}", response_class=HTMLResponse)
def conversation(request: Request, conversation_id: int):
    c = _c(request)
    with c.sessions() as s:
        conv = s.get(Conversation, conversation_id)
        if conv is None:
            raise HTTPException(404)
        messages = list(
            s.exec(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(col(Message.id))
            )
        )
        tools = list(
            s.exec(
                select(ToolCallLog)
                .where(ToolCallLog.conversation_id == conversation_id)
                .order_by(col(ToolCallLog.id))
            )
        )
        appointments = list(
            s.exec(
                select(Appointment)
                .where(Appointment.phone == conv.phone)
                .order_by(col(Appointment.start_at))
            )
        )

    # Interleave tool calls with messages by timestamp, so staff see *why* the bot said
    # what it said. Tool calls are logged just before the assistant reply they produced.
    timeline: list[dict] = []
    for m in messages:
        timeline.append(
            {"kind": "message", "at": m.created_at, "obj": m, "order": (m.created_at, 1)}
        )
    for t in tools:
        timeline.append(
            {
                "kind": "tool",
                "at": t.created_at,
                "obj": t,
                "order": (t.created_at, 0),
                "args": _pretty(t.arguments),
                "result": _pretty(t.result),
            }
        )
    timeline.sort(key=lambda x: x["order"])
    return _render(
        request,
        "conversation.html",
        conv=conv,
        timeline=timeline,
        appointments=appointments,
        services=c.clinic.services,
        doctors=c.clinic.doctors,
    )


def _pretty(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw), ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, TypeError):
        return raw


@router.post("/conversations/{conversation_id}/reply")
async def staff_reply(request: Request, conversation_id: int, text: Annotated[str, Form()]):
    if text.strip():
        await _c(request).service.send_staff_reply(conversation_id, text.strip())
    return RedirectResponse(f"/admin/conversations/{conversation_id}", status_code=303)


@router.post("/conversations/{conversation_id}/status")
def set_status(request: Request, conversation_id: int, status: Annotated[str, Form()]):
    new = ConversationStatus(status)
    reason = "Taken over from dashboard" if new == ConversationStatus.HANDOFF else None
    _c(request).service.set_status(conversation_id, new, reason)
    return RedirectResponse(f"/admin/conversations/{conversation_id}", status_code=303)


@router.get("/appointments", response_class=HTMLResponse)
def appointments(request: Request):
    c = _c(request)
    with c.sessions() as s:
        rows = list(
            s.exec(select(Appointment).order_by(col(Appointment.start_at).desc()).limit(200))
        )
    return _render(
        request,
        "appointments.html",
        rows=rows,
        services=c.clinic.services,
        doctors=c.clinic.doctors,
        now=c.scheduler.now(),
    )


@router.get("/leads", response_class=HTMLResponse)
def leads(request: Request):
    with _c(request).sessions() as s:
        rows = list(s.exec(select(Lead).order_by(col(Lead.created_at).desc()).limit(200)))
    return _render(request, "leads.html", rows=rows)


@router.get("/playground", response_class=HTMLResponse)
def playground(request: Request):
    return _render(request, "playground.html")


@router.post("/playground")
async def playground_send(
    request: Request,
    phone: Annotated[str, Form()],
    text: Annotated[str, Form()],
    name: Annotated[str, Form()] = "",
):
    """Talk to the bot from the browser, through the exact same pipeline as WhatsApp."""
    c = _c(request)
    phone = phone.strip().lstrip("+").replace(" ", "")
    await c.service.handle_incoming(phone, text.strip(), customer_name=name.strip() or None)
    with c.sessions() as s:
        conv = s.exec(select(Conversation).where(Conversation.phone == phone)).one()
    return RedirectResponse(f"/admin/conversations/{conv.id}#bottom", status_code=303)
