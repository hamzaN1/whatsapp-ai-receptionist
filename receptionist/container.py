"""Wires the application together. Every dependency can be swapped (tests, CLI, evals)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy.engine import Engine

from .agent import LLM, OpenAIChatLLM, ReceptionistAgent, ToolExecutor, UnconfiguredLLM
from .channels import ConsoleTransport, Transport, WhatsAppCloudTransport
from .clinic import ClinicConfig, Scheduler
from .config import Settings
from .db import SessionFactory, make_engine, session_factory
from .integrations.sheets import LeadSink, make_lead_sink
from .rag import Embedder, HashEmbedder, KnowledgeBase, OpenAIEmbedder
from .service import ConversationService

log = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    engine: Engine
    sessions: SessionFactory
    clinic: ClinicConfig
    scheduler: Scheduler
    knowledge: KnowledgeBase
    agent: ReceptionistAgent
    service: ConversationService
    transport: Transport


def build_container(
    settings: Settings,
    *,
    llm: LLM | None = None,
    embedder: Embedder | None = None,
    transport: Transport | None = None,
    lead_sink: LeadSink | None = None,
    now_fn: Callable[[], datetime] | None = None,
) -> Container:
    engine = make_engine(settings.database_url)
    sessions = session_factory(engine)
    clinic = ClinicConfig.load(settings.clinic_config_path)
    scheduler = Scheduler(clinic, sessions, now_fn)

    if embedder is None:
        if settings.embedding_backend == "openai" and settings.openai_api_key:
            embedder = OpenAIEmbedder(settings.openai_api_key, settings.embedding_model)
        else:
            if settings.embedding_backend == "openai":
                log.warning("No OPENAI_API_KEY: using the offline hash embedder for RAG")
            embedder = HashEmbedder()
    knowledge = KnowledgeBase.build(settings.knowledge_dir, embedder, settings.index_path)

    if llm is None:
        if settings.openai_api_key:
            llm = OpenAIChatLLM(settings.openai_api_key, settings.openai_model)
        else:
            log.warning("No OPENAI_API_KEY: the dashboard works but the agent cannot reply")
            llm = UnconfiguredLLM()

    if transport is None:
        if settings.whatsapp_enabled:
            transport = WhatsAppCloudTransport(
                settings.whatsapp_access_token,
                settings.whatsapp_phone_number_id,
                settings.whatsapp_api_version,
            )
        else:
            log.warning("WhatsApp credentials not set: replies are logged to the console")
            transport = ConsoleTransport()

    executor = ToolExecutor(
        clinic=clinic,
        scheduler=scheduler,
        knowledge=knowledge,
        lead_sink=lead_sink or make_lead_sink(settings),
        sessions=sessions,
        rag_top_k=settings.rag_top_k,
    )
    agent = ReceptionistAgent(llm, executor, clinic, scheduler.now, settings.max_agent_steps)
    service = ConversationService(sessions, agent, transport, clinic, settings.history_limit)
    return Container(
        settings, engine, sessions, clinic, scheduler, knowledge, agent, service, transport
    )
