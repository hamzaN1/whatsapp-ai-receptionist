from datetime import date, time

import pytest

from receptionist.clinic import SchedulingError

MONDAY = date(2026, 12, 14)
SUNDAY = date(2026, 12, 13)


def test_today_excludes_past_and_min_notice(container):
    # NOW is Monday 7 Dec 10:00 with 60 min notice -> earliest slot 11:00
    slots = container.scheduler.available_slots("checkup", date(2026, 12, 7))
    assert slots[0]["time"] == "11:00"


def test_closed_day_has_no_slots(container):
    assert container.scheduler.available_slots("checkup", SUNDAY) == []


def test_only_qualified_doctors_on_their_days(container):
    # Orthodontics: only Dr. Lina, who doesn't work Mondays
    assert container.scheduler.available_slots("ortho_consult", MONDAY) == []
    tuesday = container.scheduler.available_slots("ortho_consult", date(2026, 12, 15))
    assert {d["id"] for s in tuesday for d in s["doctors"]} == {"dr-lina"}


def test_service_must_fit_before_closing(container):
    # Whitening is 90 min and the clinic closes at 21:00, so the last start is 19:30
    slots = container.scheduler.available_slots("whitening", MONDAY)
    assert slots[-1]["time"] == "19:30"


def test_booking_blocks_overlapping_slots(container):
    s = container.scheduler
    s.book(patient_name="A", phone="1", service_id="whitening", day=MONDAY, start_time=time(9, 0))
    times = [x["time"] for x in s.available_slots("whitening", MONDAY)]
    # Dr. Sara is the only whitening doctor: 09:00-10:30 is now taken
    assert "09:00" not in times and "10:00" not in times and "10:30" in times
    with pytest.raises(SchedulingError):
        s.book(
            patient_name="B", phone="2", service_id="whitening", day=MONDAY, start_time=time(10, 0)
        )


def test_booking_falls_back_to_another_doctor(container):
    s = container.scheduler
    a = s.book(patient_name="A", phone="1", service_id="checkup", day=MONDAY, start_time=time(9, 0))
    b = s.book(patient_name="B", phone="2", service_id="checkup", day=MONDAY, start_time=time(9, 0))
    assert {a.doctor_id, b.doctor_id} == {"dr-sara", "dr-omar"}


@pytest.mark.parametrize(
    ("day", "start", "message"),
    [
        (SUNDAY, time(10, 0), "closed"),
        (MONDAY, time(8, 0), "opening hours"),
        (date(2026, 12, 7), time(10, 30), "too soon"),
        (date(2026, 12, 1), time(10, 0), "past"),
    ],
)
def test_invalid_bookings_are_rejected(container, day, start, message):
    with pytest.raises(SchedulingError, match=message):
        container.scheduler.book(
            patient_name="A", phone="1", service_id="checkup", day=day, start_time=start
        )


def test_unknown_service_lists_valid_ids(container):
    with pytest.raises(SchedulingError, match="Valid ids"):
        container.scheduler.available_slots("botox", MONDAY)


def test_customers_can_only_cancel_their_own_appointments(container):
    s = container.scheduler
    appt = s.book(
        patient_name="A", phone="111", service_id="checkup", day=MONDAY, start_time=time(9, 0)
    )
    with pytest.raises(SchedulingError):
        s.cancel(appt.reference, phone="222")
    assert s.cancel(appt.reference.lower(), phone="111").status == "cancelled"
    assert s.upcoming_for("111") == []
