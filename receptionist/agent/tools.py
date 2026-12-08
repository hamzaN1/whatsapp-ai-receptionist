"""Tools the agent can call, with schemas generated from Pydantic models.

Every argument is validated before anything touches the database. Errors come back to
the model as `{"error": ...}` so it can correct itself (e.g. pick another slot)
instead of the turn crashing. The customer's phone number always comes from the
WhatsApp context, never from model arguments.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError, field_validator

from ..clinic import ClinicConfig, Scheduler, SchedulingError
from ..db import SessionFactory
from ..integrations.sheets import LeadSink
from ..models import Conversation, ConversationStatus, Lead, utcnow
from ..rag import KnowledgeBase

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- arguments
class SearchKnowledgeArgs(BaseModel):
    query: str = Field(description="What to look up, e.g. 'whitening price' or 'parking'.")


class CheckAvailabilityArgs(BaseModel):
    service_id: str = Field(description="Service id from the system prompt.")
    date: dt.date = Field(description="Day to check, YYYY-MM-DD.")
    doctor_id: str | None = Field(default=None, description="Only if the customer asked for one.")


class BookAppointmentArgs(BaseModel):
    patient_name: str = Field(min_length=2, description="Patient's full name.")
    service_id: str
    date: dt.date = Field(description="YYYY-MM-DD")
    time: dt.time = Field(description="Start time HH:MM (24h), taken from check_availability.")
    doctor_id: str | None = None

    @field_validator("time", mode="before")
    @classmethod
    def _strip_seconds(cls, v: object) -> object:
        return v[:5] if isinstance(v, str) and len(v) > 5 else v


class CancelAppointmentArgs(BaseModel):
    reference: str = Field(description="Booking reference, e.g. AN-7KX2QD.")


class ListAppointmentsArgs(BaseModel):
    pass


class CaptureLeadArgs(BaseModel):
    name: str = Field(min_length=2)
    interest: str = Field(description="Treatment they're interested in, e.g. 'clear aligners'.")
    notes: str = Field(default="", description="Budget, timing, questions, preferred call time.")


class HandoffArgs(BaseModel):
    reason: str = Field(description="One line for the staff member picking this up.")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: type[BaseModel]

    def schema(self) -> dict:
        params = self.args.model_json_schema()
        params.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }


TOOLS: list[ToolSpec] = [
    ToolSpec(
        "search_knowledge_base",
        "Search clinic information: prices, insurance, policies, location, FAQs.",
        SearchKnowledgeArgs,
    ),
    ToolSpec(
        "check_availability",
        "List free appointment times for a service on a given day.",
        CheckAvailabilityArgs,
    ),
    ToolSpec(
        "book_appointment",
        "Book an appointment. Only call after the customer confirmed the summary.",
        BookAppointmentArgs,
    ),
    ToolSpec(
        "list_my_appointments", "List this customer's upcoming appointments.", ListAppointmentsArgs
    ),
    ToolSpec(
        "cancel_appointment",
        "Cancel one of this customer's appointments after they confirm.",
        CancelAppointmentArgs,
    ),
    ToolSpec(
        "capture_lead",
        "Save a sales lead for treatments the customer is considering.",
        CaptureLeadArgs,
    ),
    ToolSpec(
        "handoff_to_human",
        "Hand the conversation to clinic staff. The AI stops replying after this.",
        HandoffArgs,
    ),
]
TOOL_SCHEMAS = [t.schema() for t in TOOLS]
_BY_NAME = {t.name: t for t in TOOLS}


@dataclass(frozen=True)
class ToolContext:
    conversation_id: int
    phone: str
    customer_name: str | None = None


@dataclass
class ToolOutcome:
    result: dict
    handoff: bool = False


class ToolExecutor:
    def __init__(
        self,
        clinic: ClinicConfig,
        scheduler: Scheduler,
        knowledge: KnowledgeBase,
        lead_sink: LeadSink,
        sessions: SessionFactory,
        rag_top_k: int = 4,
    ):
        self.clinic = clinic
        self.scheduler = scheduler
        self.knowledge = knowledge
        self.lead_sink = lead_sink
        self.sessions = sessions
        self.rag_top_k = rag_top_k

    def execute(self, name: str, raw_arguments: str, ctx: ToolContext) -> ToolOutcome:
        spec = _BY_NAME.get(name)
        if spec is None:
            return ToolOutcome({"error": f"Unknown tool '{name}'."})
        try:
            args = spec.args.model_validate(json.loads(raw_arguments or "{}"))
        except (json.JSONDecodeError, ValidationError) as exc:
            return ToolOutcome({"error": f"Invalid arguments: {exc}"})
        try:
            return getattr(self, f"_{name}")(args, ctx)
        except SchedulingError as exc:
            return ToolOutcome({"error": str(exc)})
        except Exception:  # noqa: BLE001 - surface a safe error to the model, log the rest
            log.exception("Tool %s failed", name)
            return ToolOutcome({"error": "Internal error. Apologise and offer a human handoff."})

    # ------------------------------------------------------------- handlers
    def _search_knowledge_base(self, args: SearchKnowledgeArgs, ctx: ToolContext) -> ToolOutcome:
        hits = self.knowledge.search_json(args.query, self.rag_top_k)
        return ToolOutcome({"results": hits} if hits else {"results": [], "note": "No match."})

    def _check_availability(self, args: CheckAvailabilityArgs, ctx: ToolContext) -> ToolOutcome:
        slots = self.scheduler.available_slots(args.service_id, args.date, args.doctor_id)
        service = self.clinic.services[args.service_id]
        result: dict = {
            "service": service.name,
            "date": args.date.isoformat(),
            "weekday": f"{args.date:%A}",
            "duration_min": service.duration_min,
            "price_aed": service.price_aed,
            "slots": slots[:16],
        }
        if not slots:
            result["note"] = "No availability that day. Suggest checking the next open day."
        elif len(slots) > 16:
            result["note"] = f"{len(slots) - 16} later slots omitted."
        return ToolOutcome(result)

    def _book_appointment(self, args: BookAppointmentArgs, ctx: ToolContext) -> ToolOutcome:
        appt = self.scheduler.book(
            patient_name=args.patient_name,
            phone=ctx.phone,
            service_id=args.service_id,
            day=args.date,
            start_time=args.time,
            doctor_id=args.doctor_id,
            conversation_id=ctx.conversation_id,
        )
        return ToolOutcome({"booked": True, **self._appointment_json(appt)})

    def _list_my_appointments(self, args: ListAppointmentsArgs, ctx: ToolContext) -> ToolOutcome:
        appts = self.scheduler.upcoming_for(ctx.phone)
        return ToolOutcome({"appointments": [self._appointment_json(a) for a in appts]})

    def _cancel_appointment(self, args: CancelAppointmentArgs, ctx: ToolContext) -> ToolOutcome:
        appt = self.scheduler.cancel(args.reference, ctx.phone)
        return ToolOutcome({"cancelled": True, **self._appointment_json(appt)})

    def _capture_lead(self, args: CaptureLeadArgs, ctx: ToolContext) -> ToolOutcome:
        lead = Lead(
            conversation_id=ctx.conversation_id,
            name=args.name.strip(),
            phone=ctx.phone,
            interest=args.interest.strip(),
            notes=args.notes.strip(),
        )
        with self.sessions() as s:
            s.add(lead)
            s.commit()
            s.refresh(lead)
            try:
                self.lead_sink.push(lead)
                lead.synced = True
                s.add(lead)
                s.commit()
            except Exception:  # noqa: BLE001
                log.exception(
                    "Lead sync to %s failed (lead %s kept locally)", self.lead_sink.name, lead.id
                )
        return ToolOutcome({"saved": True, "lead_id": lead.id})

    def _handoff_to_human(self, args: HandoffArgs, ctx: ToolContext) -> ToolOutcome:
        with self.sessions() as s:
            conv = s.get(Conversation, ctx.conversation_id)
            if conv is not None:
                conv.status = ConversationStatus.HANDOFF
                conv.handoff_reason = args.reason
                conv.updated_at = utcnow()
                s.add(conv)
                s.commit()
        return ToolOutcome({"handed_off": True}, handoff=True)

    def _appointment_json(self, appt) -> dict:
        service = self.clinic.services.get(appt.service_id)
        doctor = self.clinic.doctors.get(appt.doctor_id)
        return {
            "reference": appt.reference,
            "status": appt.status,
            "patient_name": appt.patient_name,
            "service": service.name if service else appt.service_id,
            "doctor": doctor.name if doctor else appt.doctor_id,
            "date": f"{appt.start_at:%Y-%m-%d}",
            "weekday": f"{appt.start_at:%A}",
            "time": f"{appt.start_at:%H:%M}",
            "price_aed": service.price_aed if service else None,
        }
