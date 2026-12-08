"""WhatsApp Cloud API webhook.

Meta expects a fast 200: slow responses are retried, which is how duplicates happen.
So the handler only verifies and parses the request, then schedules processing as a
background task. Duplicates that slip through are dropped by message id in the service.
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import PlainTextResponse

from ..channels import parse_webhook, verify_signature
from ..container import Container

log = logging.getLogger(__name__)
router = APIRouter(tags=["whatsapp"])


def _container(request: Request) -> Container:
    return request.app.state.container


@router.get("/webhook", response_class=PlainTextResponse)
def verify_subscription(request: Request) -> str:
    """Meta's one-time handshake when you register the webhook URL."""
    params = request.query_params
    settings = _container(request).settings
    if (
        params.get("hub.mode") == "subscribe"
        and params.get("hub.verify_token") == settings.whatsapp_verify_token
    ):
        return params.get("hub.challenge", "")
    raise HTTPException(status_code=403, detail="Verification failed")


@router.post("/webhook")
async def receive(request: Request, background: BackgroundTasks) -> dict:
    container = _container(request)
    body = await request.body()

    secret = container.settings.whatsapp_app_secret
    if secret:
        if not verify_signature(secret, body, request.headers.get("X-Hub-Signature-256")):
            raise HTTPException(status_code=401, detail="Invalid signature")
    elif container.settings.whatsapp_enabled:
        log.warning("WHATSAPP_APP_SECRET is not set: webhook signatures are NOT verified")

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON") from exc

    service = container.service
    for msg in parse_webhook(payload):
        if msg.text:
            background.add_task(
                service.handle_incoming,
                msg.phone,
                msg.text,
                wa_message_id=msg.wa_message_id,
                customer_name=msg.customer_name,
            )
        else:
            background.add_task(
                service.handle_unsupported,
                msg.phone,
                msg.wa_message_id,
                msg.type,
                msg.customer_name,
            )
    return {"status": "received"}
