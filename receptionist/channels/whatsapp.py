"""WhatsApp Cloud API: webhook parsing, signature checks and outbound messages."""

from __future__ import annotations

import hashlib
import hmac
import logging
from dataclasses import dataclass
from typing import Protocol

import httpx

log = logging.getLogger(__name__)

MAX_TEXT_LEN = 4096  # WhatsApp hard limit for a text message body


@dataclass(frozen=True)
class IncomingMessage:
    wa_message_id: str
    phone: str  # E.164 without '+', as WhatsApp sends it
    type: str
    text: str | None
    customer_name: str | None


def verify_signature(app_secret: str, body: bytes, header: str | None) -> bool:
    """Check Meta's `X-Hub-Signature-256: sha256=<hex>` header against the raw body."""
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def parse_webhook(payload: dict) -> list[IncomingMessage]:
    """Extract customer messages from a webhook payload.

    Status callbacks (sent/delivered/read) arrive on the same webhook and are ignored.
    """
    messages: list[IncomingMessage] = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            names = {
                c.get("wa_id"): c.get("profile", {}).get("name") for c in value.get("contacts", [])
            }
            for m in value.get("messages", []):
                mtype = m.get("type", "unknown")
                text = None
                if mtype == "text":
                    text = m.get("text", {}).get("body")
                elif mtype == "button":
                    text = m.get("button", {}).get("text")
                elif mtype == "interactive":
                    inter = m.get("interactive", {})
                    reply = inter.get("button_reply") or inter.get("list_reply") or {}
                    text = reply.get("title")
                messages.append(
                    IncomingMessage(
                        wa_message_id=m["id"],
                        phone=m["from"],
                        type=mtype,
                        text=text,
                        customer_name=names.get(m["from"]),
                    )
                )
    return messages


class Transport(Protocol):
    async def send_text(self, to: str, text: str) -> None: ...


class ConsoleTransport:
    """Logs outbound messages instead of sending them. Used for local dev and tests."""

    def __init__(self, echo: bool = True):
        self.echo = echo
        self.sent: list[tuple[str, str]] = []

    async def send_text(self, to: str, text: str) -> None:
        self.sent.append((to, text))
        if self.echo:
            log.info("[console -> %s] %s", to, text)


class WhatsAppCloudTransport:
    def __init__(self, access_token: str, phone_number_id: str, api_version: str = "v21.0"):
        self.url = f"https://graph.facebook.com/{api_version}/{phone_number_id}/messages"
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {access_token}"}, timeout=15
        )

    async def send_text(self, to: str, text: str) -> None:
        for chunk in _split(text, MAX_TEXT_LEN):
            payload = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": to,
                "type": "text",
                "text": {"preview_url": False, "body": chunk},
            }
            resp = await self.client.post(self.url, json=payload)
            if resp.status_code >= 400:
                log.error("WhatsApp send failed (%s): %s", resp.status_code, resp.text)
                resp.raise_for_status()

    async def aclose(self) -> None:
        await self.client.aclose()


def _split(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, current = [], ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > limit and current:
            parts.append(current)
            current = ""
        while len(line) > limit:
            parts.append(line[:limit])
            line = line[limit:]
        current += line
    if current:
        parts.append(current)
    return parts
