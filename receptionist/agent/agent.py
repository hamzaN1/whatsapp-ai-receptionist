"""The tool-calling loop.

    history -> LLM -> (tool calls -> execute -> results back to LLM)* -> final reply

The loop is bounded by `max_steps`. If the model keeps calling tools without
answering, the conversation is handed to a human rather than looping forever.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from ..clinic import ClinicConfig
from .llm import LLM
from .prompts import build_system_prompt
from .tools import TOOL_SCHEMAS, ToolContext, ToolExecutor

log = logging.getLogger(__name__)

STEP_LIMIT_REPLY = (
    "Sorry, I couldn't sort that out myself. I've passed your message to our team "
    "and someone will reply here shortly."
)


@dataclass
class ToolCallRecord:
    name: str
    arguments: str
    result: dict


@dataclass
class AgentResult:
    reply: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    handed_off: bool = False


class ReceptionistAgent:
    def __init__(
        self,
        llm: LLM,
        executor: ToolExecutor,
        clinic: ClinicConfig,
        now_fn: Callable[[], datetime],
        max_steps: int = 6,
    ):
        self.llm = llm
        self.executor = executor
        self.clinic = clinic
        self.now_fn = now_fn
        self.max_steps = max_steps

    async def run(self, history: list[dict], ctx: ToolContext) -> AgentResult:
        messages: list[dict] = [
            {"role": "system", "content": build_system_prompt(self.clinic, self.now_fn())},
            *history,
        ]
        records: list[ToolCallRecord] = []
        handed_off = False

        for step in range(self.max_steps):
            response = await self.llm.complete(messages, TOOL_SCHEMAS)
            if not response.tool_calls:
                reply = (response.content or "").strip()
                return AgentResult(
                    reply=reply or STEP_LIMIT_REPLY, tool_calls=records, handed_off=handed_off
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in response.tool_calls
                    ],
                }
            )
            for tc in response.tool_calls:
                # tools do blocking I/O (DB, embeddings, Sheets): keep the event loop free
                outcome = await asyncio.to_thread(self.executor.execute, tc.name, tc.arguments, ctx)
                log.info("step=%d tool=%s args=%s", step, tc.name, tc.arguments)
                records.append(ToolCallRecord(tc.name, tc.arguments, outcome.result))
                handed_off = handed_off or outcome.handoff
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(outcome.result, ensure_ascii=False, default=str),
                    }
                )

        log.warning("Agent hit the step limit for conversation %s", ctx.conversation_id)
        args = json.dumps({"reason": "Agent step limit reached; needs a human."})
        outcome = await asyncio.to_thread(self.executor.execute, "handoff_to_human", args, ctx)
        records.append(ToolCallRecord("handoff_to_human", args, outcome.result))
        return AgentResult(reply=STEP_LIMIT_REPLY, tool_calls=records, handed_off=True)
