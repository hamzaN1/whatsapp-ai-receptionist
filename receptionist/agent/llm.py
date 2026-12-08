"""Thin LLM interface so the agent loop is provider-agnostic and testable."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string, exactly as the model produced it


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM(Protocol):
    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


class OpenAIChatLLM:
    def __init__(self, api_key: str, model: str):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(api_key=api_key, timeout=30, max_retries=2)
        self.model = model

    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        resp = await self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, tool_choice="auto"
        )
        msg = resp.choices[0].message
        return LLMResponse(
            content=msg.content,
            tool_calls=[
                ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments)
                for tc in (msg.tool_calls or [])
            ],
        )


class UnconfiguredLLM:
    """Placeholder so the dashboard still boots without an API key."""

    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        raise RuntimeError("OPENAI_API_KEY is not set; the agent cannot answer messages.")
