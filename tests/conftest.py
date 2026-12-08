from __future__ import annotations

import json
from datetime import datetime
from itertools import count

import pytest
from fastapi.testclient import TestClient

from receptionist.agent import LLMResponse, ToolCall
from receptionist.channels import ConsoleTransport
from receptionist.config import Settings
from receptionist.container import Container, build_container
from receptionist.rag import HashEmbedder
from receptionist.web import create_app

# Monday 7 Dec 2026, 10:00 Dubai time
NOW = datetime(2026, 12, 7, 10, 0)
_ids = count(1)


def tool(tool_name: str, /, **arguments) -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=tool_name, arguments=json.dumps(arguments))


def say(text: str) -> LLMResponse:
    return LLMResponse(content=text)


def call(*calls: ToolCall) -> LLMResponse:
    return LLMResponse(content=None, tool_calls=list(calls))


class ScriptedLLM:
    """Replays canned responses and records every request, for deterministic tests."""

    def __init__(self, *responses: LLMResponse):
        self.responses = list(responses)
        self.requests: list[list[dict]] = []

    def queue(self, *responses: LLMResponse) -> None:
        self.responses.extend(responses)

    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.requests.append(list(messages))  # snapshot: the agent keeps appending
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)


class FailingSink:
    name = "failing"

    def push(self, lead) -> None:
        raise ConnectionError("sheets down")


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="sqlite://",
        embedding_backend="hash",
        index_path=None,
        openai_api_key="",
        whatsapp_access_token="",
        whatsapp_phone_number_id="",
        whatsapp_verify_token="verify-me",
        whatsapp_app_secret="app-secret",
        admin_username="admin",
        admin_password="pw",
    )


@pytest.fixture
def llm() -> ScriptedLLM:
    return ScriptedLLM()


@pytest.fixture
def transport() -> ConsoleTransport:
    return ConsoleTransport(echo=False)


@pytest.fixture
def container(settings, llm, transport) -> Container:
    return build_container(
        settings, llm=llm, embedder=HashEmbedder(), transport=transport, now_fn=lambda: NOW
    )


@pytest.fixture
def client(settings, container) -> TestClient:
    return TestClient(create_app(settings, container))
