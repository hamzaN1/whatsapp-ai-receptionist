"""Clinic configuration and appointment scheduling.

The scheduler is deliberately deterministic and LLM-free: the model decides *what*
the customer wants, this module decides *whether it is possible*. Every booking is
re-validated here, so a hallucinated slot can never be written to the database.
"""

from __future__ import annotations

import json
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from sqlmodel import col, select

from .db import SessionFactory
from .models import Appointment, AppointmentStatus

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


class SchedulingError(Exception):
    """A booking request that cannot be fulfilled. The message is shown to the LLM."""


@dataclass(frozen=True)
class Service:
    id: str
    name: str
    name_ar: str
    duration_min: int
    price_aed: int


@dataclass(frozen=True)
class Doctor:
    id: str
    name: str
    title: str
    services: tuple[str, ...]
    days: tuple[int, ...]  # 0 = Monday


@dataclass(frozen=True)
class ClinicConfig:
    name: str
    timezone: str
    address: str
    phone: str
    slot_minutes: int
    min_notice_minutes: int
    opening_hours: dict[int, tuple[time, time] | None]
    services: dict[str, Service]
    doctors: dict[str, Doctor]

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    @classmethod
    def load(cls, path: Path) -> ClinicConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        hours: dict[int, tuple[time, time] | None] = {}
        for day, span in raw["opening_hours"].items():
            hours[WEEKDAYS.index(day)] = (
                (time.fromisoformat(span[0]), time.fromisoformat(span[1])) if span else None
            )
        return cls(
            name=raw["name"],
            timezone=raw["timezone"],
            address=raw["address"],
            phone=raw["phone"],
            slot_minutes=raw["slot_minutes"],
            min_notice_minutes=raw.get("min_notice_minutes", 60),
            opening_hours=hours,
            services={s["id"]: Service(**s) for s in raw["services"]},
            doctors={
                d["id"]: Doctor(
                    id=d["id"],
                    name=d["name"],
                    title=d["title"],
                    services=tuple(d["services"]),
                    days=tuple(WEEKDAYS.index(x) for x in d["days"]),
                )
                for d in raw["doctors"]
            },
        )

    def hours_label(self) -> str:
        parts = []
        for i, day in enumerate(WEEKDAYS):
            span = self.opening_hours.get(i)
            label = f"{span[0]:%H:%M}-{span[1]:%H:%M}" if span else "closed"
            parts.append(f"{day.title()} {label}")
        return ", ".join(parts)


class Scheduler:
    _booking_lock = threading.Lock()  # serialises check-then-insert across requests

    def __init__(
        self,
        clinic: ClinicConfig,
        sessions: SessionFactory,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.clinic = clinic
        self.sessions = sessions
        self._now_fn = now_fn

    def now(self) -> datetime:
        """Current clinic-local wall-clock time (naive)."""
        if self._now_fn:
            return self._now_fn()
        return datetime.now(self.clinic.tz).replace(tzinfo=None, second=0, microsecond=0)

    # ------------------------------------------------------------------ lookups
    def _service(self, service_id: str) -> Service:
        try:
            return self.clinic.services[service_id]
        except KeyError:
            valid = ", ".join(self.clinic.services)
            raise SchedulingError(f"Unknown service '{service_id}'. Valid ids: {valid}") from None

    def _doctors_for(self, service: Service, day: date, doctor_id: str | None) -> list[Doctor]:
        if doctor_id and doctor_id not in self.clinic.doctors:
            raise SchedulingError(f"Unknown doctor '{doctor_id}'.")
        doctors = [
            d
            for d in self.clinic.doctors.values()
            if service.id in d.services
            and day.weekday() in d.days
            and (doctor_id is None or d.id == doctor_id)
        ]
        return doctors

    def _booked(self, day: date, doctor_ids: list[str]) -> list[Appointment]:
        start = datetime.combine(day, time.min)
        with self.sessions() as s:
            return list(
                s.exec(
                    select(Appointment).where(
                        col(Appointment.doctor_id).in_(doctor_ids),
                        Appointment.status == AppointmentStatus.BOOKED,
                        Appointment.start_at >= start,
                        Appointment.start_at < start + timedelta(days=1),
                    )
                )
            )

    @staticmethod
    def _is_free(doctor_id: str, start: datetime, end: datetime, booked: list[Appointment]) -> bool:
        return not any(
            a.doctor_id == doctor_id and a.start_at < end and a.end_at > start for a in booked
        )

    # --------------------------------------------------------------- public API
    def available_slots(
        self, service_id: str, day: date, doctor_id: str | None = None
    ) -> list[dict]:
        """Free start times for a service on a day, each with the doctors free then."""
        service = self._service(service_id)
        hours = self.clinic.opening_hours.get(day.weekday())
        if hours is None:
            return []
        doctors = self._doctors_for(service, day, doctor_id)
        if not doctors:
            return []
        booked = self._booked(day, [d.id for d in doctors])

        duration = timedelta(minutes=service.duration_min)
        earliest = self.now() + timedelta(minutes=self.clinic.min_notice_minutes)
        cursor = datetime.combine(day, hours[0])
        closing = datetime.combine(day, hours[1])
        slots = []
        while cursor + duration <= closing:
            if cursor >= earliest:
                free = [
                    d for d in doctors if self._is_free(d.id, cursor, cursor + duration, booked)
                ]
                if free:
                    slots.append(
                        {
                            "time": f"{cursor:%H:%M}",
                            "doctors": [{"id": d.id, "name": d.name} for d in free],
                        }
                    )
            cursor += timedelta(minutes=self.clinic.slot_minutes)
        return slots

    def book(
        self,
        *,
        patient_name: str,
        phone: str,
        service_id: str,
        day: date,
        start_time: time,
        doctor_id: str | None = None,
        conversation_id: int | None = None,
    ) -> Appointment:
        service = self._service(service_id)
        start = datetime.combine(day, start_time)
        end = start + timedelta(minutes=service.duration_min)

        if start < self.now() + timedelta(minutes=self.clinic.min_notice_minutes):
            raise SchedulingError("That time is in the past or too soon to book.")
        hours = self.clinic.opening_hours.get(day.weekday())
        if hours is None:
            raise SchedulingError(f"The clinic is closed on {day:%A}.")
        if start_time < hours[0] or end.time() > hours[1] or end.date() != day:
            raise SchedulingError(
                f"Outside opening hours ({hours[0]:%H:%M}-{hours[1]:%H:%M} on {day:%A})."
            )
        doctors = self._doctors_for(service, day, doctor_id)
        if not doctors:
            raise SchedulingError("No doctor offers that service on that day.")

        with self._booking_lock:
            booked = self._booked(day, [d.id for d in doctors])
            free = [d for d in doctors if self._is_free(d.id, start, end, booked)]
            if not free:
                raise SchedulingError("That slot was just taken. Please check availability again.")
            appt = Appointment(
                reference=self._new_reference(),
                conversation_id=conversation_id,
                patient_name=patient_name.strip(),
                phone=phone,
                service_id=service.id,
                doctor_id=free[0].id,
                start_at=start,
                end_at=end,
            )
            with self.sessions() as s:
                s.add(appt)
                s.commit()
                s.refresh(appt)
        return appt

    def upcoming_for(self, phone: str) -> list[Appointment]:
        with self.sessions() as s:
            return list(
                s.exec(
                    select(Appointment)
                    .where(
                        Appointment.phone == phone,
                        Appointment.status == AppointmentStatus.BOOKED,
                        Appointment.start_at >= self.now(),
                    )
                    .order_by(Appointment.start_at)
                )
            )

    def cancel(self, reference: str, phone: str) -> Appointment:
        with self.sessions() as s:
            appt = s.exec(
                select(Appointment).where(Appointment.reference == reference.strip().upper())
            ).first()
            # Customers can only cancel their own bookings: the phone comes from WhatsApp,
            # never from the model, so a prompt injection can't cancel someone else's visit.
            if appt is None or appt.phone != phone:
                raise SchedulingError(f"No appointment {reference} found for this number.")
            if appt.status == AppointmentStatus.CANCELLED:
                raise SchedulingError(f"Appointment {appt.reference} is already cancelled.")
            appt.status = AppointmentStatus.CANCELLED
            s.add(appt)
            s.commit()
            s.refresh(appt)
            return appt

    @staticmethod
    def _new_reference() -> str:
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O/1/I confusion
        return "AN-" + "".join(secrets.choice(alphabet) for _ in range(6))
