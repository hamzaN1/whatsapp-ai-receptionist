import hashlib
import hmac
import json

from sqlmodel import select

from receptionist.channels.whatsapp import _split, parse_webhook
from receptionist.models import Conversation

from .conftest import say

PHONE = "971501234567"


def payload(text: str | None = "Hi", msg_id: str = "wamid.A", mtype: str = "text") -> dict:
    message = {"from": PHONE, "id": msg_id, "timestamp": "1765000000", "type": mtype}
    if mtype == "text":
        message["text"] = {"body": text}
    elif mtype == "audio":
        message["audio"] = {"id": "media-1", "mime_type": "audio/ogg"}
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "WABA",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messaging_product": "whatsapp",
                            "metadata": {
                                "display_phone_number": "97140000000",
                                "phone_number_id": "123",
                            },
                            "contacts": [{"profile": {"name": "Aisha"}, "wa_id": PHONE}],
                            "messages": [message],
                        },
                    }
                ],
            }
        ],
    }


def signed_post(client, body: dict, secret: str = "app-secret"):
    raw = json.dumps(body).encode()
    sig = "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
    return client.post(
        "/webhook",
        content=raw,
        headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"},
    )


def test_verification_handshake(client):
    ok = client.get(
        "/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "verify-me", "hub.challenge": "12345"},
    )
    assert ok.status_code == 200 and ok.text == "12345"
    bad = client.get(
        "/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "nope", "hub.challenge": "12345"},
    )
    assert bad.status_code == 403


def test_rejects_bad_signature(client):
    assert signed_post(client, payload(), secret="wrong").status_code == 401
    assert client.post("/webhook", json=payload()).status_code == 401  # no header at all


def test_text_message_end_to_end(client, llm, transport, container):
    llm.queue(say("Hello Aisha! How can I help?"))
    resp = signed_post(client, payload("Hi"))
    assert resp.status_code == 200
    assert transport.sent == [(PHONE, "Hello Aisha! How can I help?")]
    with container.sessions() as s:
        assert s.exec(select(Conversation)).one().customer_name == "Aisha"


def test_meta_retries_are_deduplicated(client, llm, transport):
    llm.queue(say("Hello!"))
    signed_post(client, payload("Hi", msg_id="wamid.SAME"))
    signed_post(client, payload("Hi", msg_id="wamid.SAME"))
    assert len(transport.sent) == 1


def test_non_text_messages_get_a_polite_reply(client, llm, transport):
    signed_post(client, payload(None, mtype="audio"))
    assert "text" in transport.sent[0][1]
    assert llm.requests == []


def test_status_callbacks_are_ignored():
    status_only = {
        "entry": [{"changes": [{"value": {"statuses": [{"id": "x", "status": "read"}]}}]}]
    }
    assert parse_webhook(status_only) == []


def test_interactive_button_reply_is_read_as_text():
    body = payload()
    msg = body["entry"][0]["changes"][0]["value"]["messages"][0]
    msg.pop("text")
    msg.update(
        type="interactive",
        interactive={"type": "button_reply", "button_reply": {"id": "y", "title": "Yes"}},
    )
    assert parse_webhook(body)[0].text == "Yes"


def test_long_replies_are_split_under_whatsapp_limit():
    parts = _split("line\n" * 2000, 4096)
    assert len(parts) == 3 and all(len(p) <= 4096 for p in parts)
    assert "".join(parts) == "line\n" * 2000
