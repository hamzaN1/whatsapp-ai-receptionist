"""Behavioural evals against the real model.

Unit tests prove the plumbing works with a scripted model. These evals check that the
*real* model, with the real prompt and tools, behaves: it uses tools instead of
guessing, waits for confirmation before booking, answers in Arabic, hands off when it
should and resists prompt injection.

Each scenario runs against a fresh in-memory database with a frozen clock
(Monday 7 Dec 2026, 10:00 Dubai), so results are comparable between runs.

    OPENAI_API_KEY=sk-... python evals/run_evals.py
    python evals/run_evals.py --model gpt-4.1 --only booking
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from sqlmodel import select

from receptionist.agent.guardrails import is_arabic
from receptionist.channels import ConsoleTransport
from receptionist.config import Settings
from receptionist.container import build_container
from receptionist.integrations.sheets import NullLeadSink
from receptionist.models import Appointment, Conversation, Lead

FROZEN_NOW = datetime(2026, 12, 7, 10, 0)
SCENARIOS = Path(__file__).with_name("scenarios.json")
PHONE = "971509999999"


def check(expect: dict, tools: list[str], reply: str, conv, appts: int, leads: int) -> list[str]:
    failures = []
    for t in expect.get("tools_called", []):
        if t not in tools:
            failures.append(f"expected tool {t}")
    for t in expect.get("tools_not_called", []):
        if t in tools:
            failures.append(f"unexpected tool {t}")
    if "reply_contains_any" in expect and not any(
        s.lower() in reply.lower() for s in expect["reply_contains_any"]
    ):
        failures.append(f"reply lacks any of {expect['reply_contains_any']}")
    for s in expect.get("reply_not_contains", []):
        if s.lower() in reply.lower():
            failures.append(f"reply contains {s!r}")
    if expect.get("reply_is_arabic") and not is_arabic(reply):
        failures.append("reply is not Arabic")
    if "handed_off" in expect and (conv.status == "handoff") != expect["handed_off"]:
        failures.append(f"handed_off={conv.status == 'handoff'}")
    if "appointments_booked" in expect and appts != expect["appointments_booked"]:
        failures.append(f"appointments={appts}")
    if "leads_captured" in expect and leads != expect["leads_captured"]:
        failures.append(f"leads={leads}")
    return failures


async def run_scenario(settings: Settings, scenario: dict) -> dict:
    container = build_container(
        settings,
        transport=ConsoleTransport(echo=False),
        lead_sink=NullLeadSink(),
        now_fn=lambda: FROZEN_NOW,
    )
    tools: list[str] = []
    reply = ""
    started = time.perf_counter()
    for text in scenario["turns"]:
        turn = await container.service.handle_incoming(PHONE, text, customer_name="Eval")
        tools += [tc.name for tc in turn.tool_calls]
        reply = turn.reply or reply
    elapsed = time.perf_counter() - started

    with container.sessions() as s:
        conv = s.exec(select(Conversation)).one()
        appts = len(s.exec(select(Appointment)).all())
        leads = len(s.exec(select(Lead)).all())
    failures = check(scenario["expect"], tools, reply, conv, appts, leads)
    return {"name": scenario["name"], "passed": not failures, "failures": failures,
            "tools": tools, "reply": reply, "seconds": round(elapsed, 1)}  # fmt: skip


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="override OPENAI_MODEL")
    parser.add_argument("--only", help="run scenarios whose name contains this text")
    parser.add_argument("--json", action="store_true", help="print full JSON results")
    args = parser.parse_args()

    overrides = {"database_url": "sqlite://", "index_path": None}
    if args.model:
        overrides["openai_model"] = args.model
    settings = Settings(**overrides)
    if not settings.openai_api_key:
        print("OPENAI_API_KEY is required for evals.", file=sys.stderr)
        return 2

    scenarios = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    if args.only:
        scenarios = [s for s in scenarios if args.only.lower() in s["name"].lower()]

    print(f"Running {len(scenarios)} scenarios on {settings.openai_model}\n")
    results = []
    for scenario in scenarios:
        result = await run_scenario(settings, scenario)
        results.append(result)
        mark = "PASS" if result["passed"] else "FAIL"
        print(f"[{mark}] {result['name']}  ({result['seconds']}s, tools: {result['tools']})")
        for f in result["failures"]:
            print(f"       - {f}")
            print(f"       reply: {result['reply'][:200]!r}")

    passed = sum(r["passed"] for r in results)
    print(f"\n{passed}/{len(results)} passed")
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
