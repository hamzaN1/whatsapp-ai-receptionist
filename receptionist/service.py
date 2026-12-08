"""Conversation orchestration: one inbound message in, at most one reply out.

Responsibilities, in order:
1. Drop duplicate webhook deliveries (by WhatsApp message id).
2. Persist the message and find/create the conversation.
3. Stay silent if a human owns the conversation (handoff mode).
4. Short-circuit emergencies with a fixed safety reply plus handoff (no LLM).
5. Run the agent on recent history, log its tool calls, send and store the reply.

Messages from the same phone are processed one at a time (per-phone lock), so a
customer who sends three quick messages gets coherent, ordered answers.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field

from sqlmodel import select

from .agent import AgentResult, ReceptionistAgent, ToolCallRecord, ToolContext
from .agent.guardrails import emergency_reply, is_arabic, is_emergency
from .channels import Transport
from .clinic import ClinicConfig
from .db import SessionFactory
from .models import Conversation, ConversationStatus, Message, Role, ToolCallLog, utcnow

log = logging.getLogger(__name__)

ERROR_REPLY = (
    "Sorry, I'm having a technical problem right now. I've passed your message to our "
    "team and someone will reply here shortly."
)
UNSUPPORTED_REPLY = "Thanks! I can only read text messages for now. Could you type your question?"
UNSUPPORTED_REPLY_AR = "شكرًا لك! أستطيع قراءة الرسائل النصية فقط حاليًا. هل يمكنك كتابة سؤالك؟"


@dataclass
class TurnResult:
    reply: str | None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    handed_off: bool = False
    skipped_reason: str | None = None


class ConversationService:
    def __init__(
        self,
        sessions: SessionFactory,
        agent: ReceptionistAgent,
        transport: Transport,
        clinic: ClinicConfig,
        history_limit: int = 20,
    ):
        self.sessions = sessions
        self.agent = agent
        self.transport = transport
        self.clinic = clinic
        self.history_limit = history_limit
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    # ------------------------------------------------------------ inbound
    async def handle_incoming(
        self,
        phone: str,
        text: str,
        *,
        wa_message_id: str | None = None,
        customer_name: str | None = None,
    ) -> TurnResult:
        async with self._locks[phone]:
            with self.sessions() as s:
                if (
                    wa_message_id
                    and s.exec(
                        select(Message.id).where(Message.wa_message_id == wa_message_id)
                    ).first()
                ):
                    return TurnResult(reply=None, skipped_reason="duplicate")

                conv = self._get_or_create(s, phone, customer_name)
                s.add(
                    Message(
                        conversation_id=conv.id,
                        role=Role.USER,
                        content=text,
                        wa_message_id=wa_message_id,
                    )
                )
                conv.updated_at = utcnow()
                s.add(conv)
                s.commit()
                conv_id, status, name = conv.id, conv.status, conv.customer_name

            if status == ConversationStatus.HANDOFF:
                return TurnResult(reply=None, skipped_reason="handoff")

            if is_emergency(text):
                result = AgentResult(reply=emergency_reply(self.clinic, text), handed_off=True)
                self._set_handoff(conv_id, "Possible dental emergency (keyword guardrail)")
            else:
                ctx = ToolContext(conversation_id=conv_id, phone=phone, customer_name=name)
                try:
                    result = await self.agent.run(self._history(conv_id), ctx)
                except Exception:  # noqa: BLE001 - LLM outage must not leave the customer hanging
                    log.exception("Agent failed for conversation %s", conv_id)
                    result = AgentResult(reply=ERROR_REPLY, handed_off=True)
                    self._set_handoff(conv_id, "AI error while answering; please reply manually")

            self._record_turn(conv_id, result)
            await self._send(phone, result.reply)
            return TurnResult(result.reply, result.tool_calls, result.handed_off)

    async def handle_unsupported(
        self, phone: str, wa_message_id: str, kind: str, customer_name: str | None = None
    ) -> TurnResult:
        """Voice notes, images etc.: log them and ask for text (unless a human owns the chat)."""
        async with self._locks[phone]:
            with self.sessions() as s:
                if s.exec(select(Message.id).where(Message.wa_message_id == wa_message_id)).first():
                    return TurnResult(reply=None, skipped_reason="duplicate")
                conv = self._get_or_create(s, phone, customer_name)
                s.add(
                    Message(
                        conversation_id=conv.id,
                        role=Role.USER,
                        content=f"[{kind} message]",
                        wa_message_id=wa_message_id,
                    )
                )
                s.commit()
                conv_id, status = conv.id, conv.status
                arabic_history = any(
                    is_arabic(m.content)
                    for m in s.exec(select(Message).where(Message.conversation_id == conv_id))
                )
            if status == ConversationStatus.HANDOFF:
                return TurnResult(reply=None, skipped_reason="handoff")
            reply = UNSUPPORTED_REPLY_AR if arabic_history else UNSUPPORTED_REPLY
            self._record_turn(conv_id, AgentResult(reply=reply))
            await self._send(phone, reply)
            return TurnResult(reply=reply)

    # -------------------------------------------------------------- staff
    async def send_staff_reply(self, conversation_id: int, text: str) -> None:
        """A staff reply takes the conversation over from the bot."""
        with self.sessions() as s:
            conv = s.get(Conversation, conversation_id)
            if conv is None:
                raise KeyError(conversation_id)
            s.add(Message(conversation_id=conv.id, role=Role.STAFF, content=text))
            if conv.status != ConversationStatus.HANDOFF:
                conv.status = ConversationStatus.HANDOFF
                conv.handoff_reason = "Staff took over"
            conv.updated_at = utcnow()
            s.add(conv)
            s.commit()
            phone = conv.phone
        await self._send(phone, text)

    def set_status(
        self, conversation_id: int, status: ConversationStatus, reason: str | None = None
    ) -> None:
        with self.sessions() as s:
            conv = s.get(Conversation, conversation_id)
            if conv is None:
                raise KeyError(conversation_id)
            conv.status = status
            conv.handoff_reason = reason if status == ConversationStatus.HANDOFF else None
            conv.updated_at = utcnow()
            s.add(conv)
            s.commit()

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _get_or_create(s, phone: str, customer_name: str | None) -> Conversation:
        conv = s.exec(select(Conversation).where(Conversation.phone == phone)).first()
        if conv is None:
            conv = Conversation(phone=phone, customer_name=customer_name)
            s.add(conv)
            s.flush()
        elif customer_name and not conv.customer_name:
            conv.customer_name = customer_name
        return conv

    def _history(self, conversation_id: int) -> list[dict]:
        with self.sessions() as s:
            rows = list(
                s.exec(
                    select(Message)
                    .where(Message.conversation_id == conversation_id)
                    .order_by(Message.id.desc())  # type: ignore[union-attr]
                    .limit(self.history_limit)
                )
            )
        history = []
        for m in reversed(rows):
            if m.role == Role.USER:
                history.append({"role": "user", "content": m.content})
            elif m.role == Role.STAFF:
                history.append({"role": "assistant", "content": f"[Clinic staff] {m.content}"})
            else:
                history.append({"role": "assistant", "content": m.content})
        return history

    def _set_handoff(self, conversation_id: int, reason: str) -> None:
        self.set_status(conversation_id, ConversationStatus.HANDOFF, reason)

    def _record_turn(self, conversation_id: int, result: AgentResult) -> None:
        with self.sessions() as s:
            for tc in result.tool_calls:
                s.add(
                    ToolCallLog(
                        conversation_id=conversation_id,
                        name=tc.name,
                        arguments=tc.arguments,
                        result=json.dumps(tc.result, ensure_ascii=False, default=str),
                    )
                )
            s.add(
                Message(conversation_id=conversation_id, role=Role.ASSISTANT, content=result.reply)
            )
            s.commit()

    async def _send(self, phone: str, text: str) -> None:
        try:
            await self.transport.send_text(phone, text)
        except Exception:  # noqa: BLE001 - message is stored; staff can see it wasn't sent
            log.exception("Failed to deliver message to %s", phone)
