"""Staff console: inbox with tool traces, handoffs, appointment book, leads, playground."""

from __future__ import annotations

import json
import secrets
from datetime import UTC, date, datetime
from itertools import groupby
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

# How each tool call reads in the thread. Staff see what the bot *did*, in plain words.
TOOL_LABELS = {
    "search_knowledge_base": "Looked up clinic information",
    "check_availability": "Checked the appointment book",
    "book_appointment": "Booked an appointment",
    "list_my_appointments": "Looked up their appointments",
    "cancel_appointment": "Cancelled an appointment",
    "capture_lead": "Saved a sales lead",
    "handoff_to_human": "Asked for a staff member",
}


def require_admin(request: Request, creds: Annotated[HTTPBasicCredentials, Depends(security)]):
    settings = request.app.state.container.settings
    ok_user = secrets.compare_digest(creds.username.encode(), settings.admin_username.encode())
    ok_pass = secrets.compare_digest(creds.password.encode(), settings.admin_password.encode())
    if not (ok_user and ok_pass):
        raise HTTPException(401, "Unauthorized", headers={"WWW-Authenticate": "Basic"})


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)], include_in_schema=False)


def _c(request: Request) -> Container:
    return request.app.state.container


def _to_local(dt: datetime, request: Request) -> datetime:
    return dt.replace(tzinfo=UTC).astimezone(_c(request).clinic.tz)


def _when(dt: datetime | None, request: Request) -> str:
    """Short, human timestamp: '14:05' today, 'Mon 14:05' this week, else '3 Dec'."""
    if dt is None:
        return ""
    local = _to_local(dt, request)
    today = datetime.now(_c(request).clinic.tz).date()
    if local.date() == today:
        return f"{local:%H:%M}"
    if (today - local.date()).days < 7:
        return f"{local:%a %H:%M}"
    return f"{local.day} {local:%b}"


def _render(request: Request, name: str, **ctx) -> HTMLResponse:
    container = _c(request)
    return templates.TemplateResponse(
        request,
        name,
        {
            "clinic": container.clinic,
            "when": lambda dt: _when(dt, request),
            "services": container.clinic.services,
            "doctors": container.clinic.doctors,
            **ctx,
        },
    )


def _inbox(request: Request) -> dict:
    """Conversations for the left rail: chats waiting for staff first, then by recency."""
    c = _c(request)
    now = c.scheduler.now()
    with c.sessions() as s:
        convs = list(
            s.exec(select(Conversation).order_by(col(Conversation.updated_at).desc()).limit(100))
        )
        last = {}
        for conv in convs:
            last[conv.id] = s.exec(
                select(Message)
                .where(Message.conversation_id == conv.id)
                .order_by(col(Message.id).desc())
            ).first()
        upcoming = s.exec(
            select(func.count()).where(
                Appointment.status == AppointmentStatus.BOOKED, Appointment.start_at >= now
            )
        ).one()
        leads = s.exec(select(func.count()).select_from(Lead)).one()
    waiting = [c for c in convs if c.status == ConversationStatus.HANDOFF]
    handled = [c for c in convs if c.status != ConversationStatus.HANDOFF]
    return {"waiting": waiting, "handled": handled, "last": last, "upcoming": upcoming,
            "lead_count": leads}  # fmt: skip


@router.get("", response_class=HTMLResponse)
def inbox(request: Request):
    return _render(request, "inbox.html", conv=None, nav="inbox", **_inbox(request))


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
        leads = list(s.exec(select(Lead).where(Lead.phone == conv.phone)))

    # Interleave tool calls with messages by timestamp, so staff see *why* the bot said
    # what it said. Tool calls are logged just before the assistant reply they produced.
    timeline: list[dict] = []
    for m in messages:
        timeline.append({"kind": "message", "obj": m, "order": (m.created_at, 1)})
    for t in tools:
        timeline.append(
            {
                "kind": "tool",
                "obj": t,
                "order": (t.created_at, 0),
                "label": TOOL_LABELS.get(t.name, t.name),
                "summary": _tool_summary(t),
                "failed": '"error"' in t.result,
                "args": _pretty(t.arguments),
                "result": _pretty(t.result),
            }
        )
    timeline.sort(key=lambda x: x["order"])
    return _render(
        request,
        "inbox.html",
        conv=conv,
        timeline=timeline,
        appointments=appointments,
        leads=leads,
        nav="inbox",
        **_inbox(request),
    )


def _tool_summary(t: ToolCallLog) -> str:
    """One short fact from the tool call, so the trace is readable without expanding it."""
    try:
        args, result = json.loads(t.arguments or "{}"), json.loads(t.result)
    except json.JSONDecodeError:
        return ""
    if "error" in result:
        return str(result["error"])[:90]
    match t.name:
        case "search_knowledge_base":
            return f"“{args.get('query', '')}”"
        case "check_availability":
            n = len(result.get("slots", []))
            return f"{result.get('weekday', '')} {result.get('date', '')}: {n} free slot{'s' * (n != 1)}"
        case "book_appointment" | "cancel_appointment":
            return f"{result.get('reference', '')}, {result.get('weekday', '')} {result.get('time', '')}"
        case "capture_lead":
            return f"{args.get('name', '')}, interested in {args.get('interest', '')}"
        case "handoff_to_human":
            return args.get("reason", "")
    return ""


def _pretty(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw), ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, TypeError):
        return raw


@router.post("/conversations/{conversation_id}/reply")
async def staff_reply(request: Request, conversation_id: int, text: Annotated[str, Form()]):
    if text.strip():
        await _c(request).service.send_staff_reply(conversation_id, text.strip())
    return RedirectResponse(f"/admin/conversations/{conversation_id}#end", status_code=303)


@router.post("/conversations/{conversation_id}/status")
def set_status(request: Request, conversation_id: int, status: Annotated[str, Form()]):
    new = ConversationStatus(status)
    reason = "Taken over from the console" if new == ConversationStatus.HANDOFF else None
    _c(request).service.set_status(conversation_id, new, reason)
    return RedirectResponse(f"/admin/conversations/{conversation_id}", status_code=303)


@router.get("/appointments", response_class=HTMLResponse)
def appointments(request: Request, past: bool = False):
    c = _c(request)
    today = datetime.combine(c.scheduler.now().date(), datetime.min.time())
    with c.sessions() as s:
        q = select(Appointment)
        q = (
            q.where(Appointment.start_at < today).order_by(col(Appointment.start_at).desc())
            if past
            else q.where(Appointment.start_at >= today).order_by(col(Appointment.start_at))
        )
        rows = list(s.exec(q.limit(300)))
    days: list[tuple[date, list[Appointment]]] = [
        (day, list(group)) for day, group in groupby(rows, key=lambda a: a.start_at.date())
    ]
    return _render(request, "appointments.html", days=days, past=past,
                   today=c.scheduler.now().date(), nav="appointments")  # fmt: skip


@router.get("/leads", response_class=HTMLResponse)
def leads(request: Request):
    with _c(request).sessions() as s:
        rows = list(s.exec(select(Lead).order_by(col(Lead.created_at).desc()).limit(200)))
    return _render(request, "leads.html", rows=rows, nav="leads")


@router.get("/playground", response_class=HTMLResponse)
def playground(request: Request):
    return _render(request, "playground.html", nav="playground")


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
    return RedirectResponse(f"/admin/conversations/{conv.id}#end", status_code=303)
