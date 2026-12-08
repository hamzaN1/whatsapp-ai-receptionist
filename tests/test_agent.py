import asyncio
import json

from sqlmodel import select

from receptionist.agent.agent import STEP_LIMIT_REPLY
from receptionist.container import build_container
from receptionist.models import Appointment, Conversation, Lead, Message, ToolCallLog
from receptionist.rag import HashEmbedder
from receptionist.service import ERROR_REPLY

from .conftest import NOW, FailingSink, ScriptedLLM, call, say, tool

PHONE = "971501234567"


def run(coro):
    return asyncio.run(coro)


def test_full_booking_flow(container, llm, transport):
    llm.queue(
        call(tool("check_availability", service_id="cleaning", date="2026-12-14")),
        say("On Monday 14 Dec I have 09:00 with Dr. Sara. What's the patient's full name?"),
    )
    turn = run(
        container.service.handle_incoming(
            PHONE, "Can I book a cleaning Monday?", customer_name="Aisha"
        )
    )
    assert turn.tool_calls[0].result["slots"][0]["time"] == "09:00"

    llm.queue(
        call(
            tool(
                "book_appointment",
                patient_name="Aisha Khan",
                service_id="cleaning",
                date="2026-12-14",
                time="09:00",
            )
        ),
        say("Booked! Your reference is in the confirmation."),
    )
    turn = run(container.service.handle_incoming(PHONE, "Aisha Khan, yes please book 9"))
    result = turn.tool_calls[0].result
    assert result["booked"] is True and result["reference"].startswith("AN-")

    with container.sessions() as s:
        appt = s.exec(select(Appointment)).one()
        assert (appt.phone, appt.patient_name, appt.doctor_id) == (PHONE, "Aisha Khan", "dr-sara")
        assert len(s.exec(select(ToolCallLog)).all()) == 2
        assert [m.role for m in s.exec(select(Message))] == ["user", "assistant"] * 2

    assert transport.sent[-1] == (PHONE, "Booked! Your reference is in the confirmation.")


def test_history_and_tool_results_are_sent_to_the_model(container, llm):
    llm.queue(say("Hello!"))
    run(container.service.handle_incoming(PHONE, "Hi"))
    llm.queue(
        call(tool("search_knowledge_base", query="parking")), say("Free parking in Cluster D.")
    )
    run(container.service.handle_incoming(PHONE, "Is there parking?"))

    second_request = llm.requests[1]
    assert second_request[0]["role"] == "system" and "Al Noor" in second_request[0]["content"]
    assert [m["content"] for m in second_request[1:]] == ["Hi", "Hello!", "Is there parking?"]

    tool_msg = llm.requests[2][-1]
    assert tool_msg["role"] == "tool"
    assert "Cluster D" in json.loads(tool_msg["content"])["results"][0]["text"]


def test_system_prompt_has_current_date(container, llm):
    llm.queue(say("Hi"))
    run(container.service.handle_incoming(PHONE, "hello"))
    assert "Monday 07 December 2026" in llm.requests[0][0]["content"]


def test_invalid_tool_arguments_are_returned_to_the_model(container, llm):
    llm.queue(
        call(
            tool(
                "book_appointment",
                patient_name="A",
                service_id="cleaning",
                date="tomorrow",
                time="09:00",
            )
        ),
        say("Which date would you like?"),
    )
    turn = run(container.service.handle_incoming(PHONE, "book me"))
    assert "Invalid arguments" in turn.tool_calls[0].result["error"]
    assert turn.reply == "Which date would you like?"


def test_scheduling_errors_let_the_model_recover(container, llm):
    llm.queue(
        call(
            tool(
                "book_appointment",
                patient_name="Sam Lee",
                service_id="checkup",
                date="2026-12-13",
                time="10:00",
            )
        ),
        say("Sorry, we're closed on Sundays. Would Monday work?"),
    )
    turn = run(container.service.handle_incoming(PHONE, "Sunday 10am please"))
    assert "closed" in turn.tool_calls[0].result["error"]
    with container.sessions() as s:
        assert s.exec(select(Appointment)).all() == []


def test_model_cannot_cancel_someone_elses_booking(container, llm):
    other = container.scheduler.book(
        patient_name="Other",
        phone="971500000999",
        service_id="checkup",
        day=NOW.date().replace(day=14),
        start_time=NOW.time(),
    )
    llm.queue(call(tool("cancel_appointment", reference=other.reference)), say("Not found."))
    turn = run(container.service.handle_incoming(PHONE, f"cancel {other.reference}"))
    assert "error" in turn.tool_calls[0].result
    assert container.scheduler.upcoming_for("971500000999")[0].status == "booked"


def test_handoff_silences_the_bot(container, llm, transport):
    llm.queue(
        call(tool("handoff_to_human", reason="Wants to dispute a bill")),
        say("I've passed this to our team."),
    )
    turn = run(container.service.handle_incoming(PHONE, "I was overcharged!"))
    assert turn.handed_off

    sent_before = len(transport.sent)
    turn = run(container.service.handle_incoming(PHONE, "hello??"))
    assert turn.reply is None and turn.skipped_reason == "handoff"
    assert len(transport.sent) == sent_before  # bot stayed quiet
    assert llm.responses == []  # and never called the model


def test_emergency_skips_the_llm(container, llm, transport):
    turn = run(container.service.handle_incoming(PHONE, "My son's tooth got knocked out!"))
    assert turn.handed_off and "998" in turn.reply
    assert llm.requests == []
    with container.sessions() as s:
        conv = s.exec(select(Conversation)).one()
        assert conv.status == "handoff" and "emergency" in conv.handoff_reason


def test_emergency_reply_in_arabic(container):
    turn = run(container.service.handle_incoming(PHONE, "عندي نزيف قوي بعد خلع الضرس"))
    assert "998" in turn.reply and "العيادة" in turn.reply


def test_llm_outage_hands_off_gracefully(container, llm, transport):
    async def boom(messages, tools):
        raise TimeoutError("openai timeout")

    llm.complete = boom
    turn = run(container.service.handle_incoming(PHONE, "hi"))
    assert turn.reply == ERROR_REPLY and turn.handed_off
    assert transport.sent[-1] == (PHONE, ERROR_REPLY)


def test_step_limit_hands_off(container, llm):
    llm.queue(*[call(tool("search_knowledge_base", query="x")) for _ in range(6)])
    turn = run(container.service.handle_incoming(PHONE, "loop forever"))
    assert turn.reply == STEP_LIMIT_REPLY and turn.handed_off
    assert turn.tool_calls[-1].name == "handoff_to_human"


def test_lead_is_kept_when_sheet_sync_fails(settings, transport):
    llm = ScriptedLLM(
        call(tool("capture_lead", name="Omar", interest="clear aligners", notes="budget 12k")),
        say("Thanks Omar, our orthodontist's team will call you."),
    )
    container = build_container(
        settings,
        llm=llm,
        embedder=HashEmbedder(),
        transport=transport,
        lead_sink=FailingSink(),
        now_fn=lambda: NOW,
    )
    turn = run(container.service.handle_incoming(PHONE, "aligners price? call me"))
    assert turn.tool_calls[0].result["saved"] is True
    with container.sessions() as s:
        lead = s.exec(select(Lead)).one()
        assert (lead.phone, lead.interest, lead.synced) == (PHONE, "clear aligners", False)


def test_duplicate_whatsapp_delivery_is_ignored(container, llm, transport):
    llm.queue(say("Hi there"))
    first = run(container.service.handle_incoming(PHONE, "hi", wa_message_id="wamid.1"))
    second = run(container.service.handle_incoming(PHONE, "hi", wa_message_id="wamid.1"))
    assert first.reply == "Hi there" and second.skipped_reason == "duplicate"
    assert len(transport.sent) == 1
