"""Database tables.

Timestamps (`created_at`, `updated_at`) are naive UTC. Appointment times are naive
*clinic-local* times: the clinic lives in a single time zone, and storing wall-clock
times keeps scheduling queries simple.
"""

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import NaiveDatetime
from sqlmodel import Field, SQLModel


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class ConversationStatus(StrEnum):
    BOT = "bot"  # the AI answers
    HANDOFF = "handoff"  # a human owns the conversation; the AI stays quiet


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    STAFF = "staff"


class Conversation(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    phone: str = Field(index=True, unique=True)
    customer_name: str | None = None
    status: str = Field(default=ConversationStatus.BOT)
    handoff_reason: str | None = None
    created_at: NaiveDatetime = Field(default_factory=utcnow)
    updated_at: NaiveDatetime = Field(default_factory=utcnow)


class Message(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    conversation_id: int = Field(foreign_key="conversation.id", index=True)
    role: str
    content: str
    # WhatsApp message id, used to drop webhook retries (Meta redelivers on slow 200s)
    wa_message_id: str | None = Field(default=None, unique=True)
    created_at: NaiveDatetime = Field(default_factory=utcnow)


class ToolCallLog(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    conversation_id: int = Field(foreign_key="conversation.id", index=True)
    name: str
    arguments: str
    result: str
    created_at: NaiveDatetime = Field(default_factory=utcnow)


class AppointmentStatus(StrEnum):
    BOOKED = "booked"
    CANCELLED = "cancelled"


class Appointment(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    reference: str = Field(index=True, unique=True)
    conversation_id: int | None = Field(default=None, foreign_key="conversation.id")
    patient_name: str
    phone: str = Field(index=True)
    service_id: str
    doctor_id: str
    start_at: NaiveDatetime = Field(index=True)
    end_at: NaiveDatetime
    status: str = Field(default=AppointmentStatus.BOOKED)
    created_at: NaiveDatetime = Field(default_factory=utcnow)


class Lead(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    conversation_id: int | None = Field(default=None, foreign_key="conversation.id")
    name: str
    phone: str
    interest: str
    notes: str = ""
    synced: bool = False
    created_at: NaiveDatetime = Field(default_factory=utcnow)
