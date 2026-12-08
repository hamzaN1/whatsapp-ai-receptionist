from sqlmodel import select

from receptionist.models import Conversation

from .conftest import call, say, tool

AUTH = ("admin", "pw")


def test_dashboard_requires_auth(client):
    assert client.get("/admin").status_code == 401
    assert client.get("/admin", auth=("admin", "wrong")).status_code == 401
    assert client.get("/admin", auth=AUTH).status_code == 200


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["knowledge_chunks"] > 10


def test_playground_runs_the_real_pipeline(client, llm, container):
    llm.queue(
        call(tool("search_knowledge_base", query="whitening price")), say("Whitening is AED 1,800.")
    )
    resp = client.post(
        "/admin/playground",
        auth=AUTH,
        data={"phone": "+971 50 000 0001", "name": "Demo", "text": "whitening price?"},
    )
    assert resp.status_code == 200  # followed the redirect to the conversation page
    assert "Whitening is AED 1,800." in resp.text
    assert "search_knowledge_base" in resp.text  # tool trace is visible to staff
    with container.sessions() as s:
        assert s.exec(select(Conversation)).one().phone == "971500000001"


def test_staff_reply_takes_over_and_resolve_returns_to_bot(client, llm, transport, container):
    llm.queue(say("Hi!"))
    client.post("/admin/playground", auth=AUTH, data={"phone": "971500000002", "text": "hi"})
    with container.sessions() as s:
        conv_id = s.exec(select(Conversation)).one().id

    client.post(f"/admin/conversations/{conv_id}/reply", auth=AUTH, data={"text": "Dr. Sara here"})
    assert transport.sent[-1] == ("971500000002", "Dr. Sara here")
    with container.sessions() as s:
        assert s.get(Conversation, conv_id).status == "handoff"

    client.post(f"/admin/conversations/{conv_id}/status", auth=AUTH, data={"status": "bot"})
    with container.sessions() as s:
        assert s.get(Conversation, conv_id).status == "bot"


def test_list_pages_render(client):
    for path in ("/admin/appointments", "/admin/leads", "/admin/playground"):
        assert client.get(path, auth=AUTH).status_code == 200
