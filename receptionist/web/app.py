from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from ..config import Settings, get_settings
from ..container import Container, build_container
from . import admin, webhook


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    settings = settings or get_settings()
    container = container or build_container(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        close = getattr(container.transport, "aclose", None)
        if close:
            await close()

    app = FastAPI(title="WhatsApp AI Receptionist", version="0.1.0", lifespan=lifespan)
    app.state.container = container
    app.include_router(webhook.router)
    app.include_router(admin.router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/admin")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "whatsapp": settings.whatsapp_enabled,
            "knowledge_chunks": len(container.knowledge.chunks),
            "embedder": container.knowledge.embedder.name,
        }

    return app
