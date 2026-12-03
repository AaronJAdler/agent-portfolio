import json

import httpx
import pytest
from conftest import USER
from fakes import ScriptedModel, tool_call
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from repo_assistant.agent import build_graph
from repo_assistant.api import Deps, create_app


def _client(settings, store, toolkit, model) -> httpx.AsyncClient:
    graph = build_graph(model, toolkit, USER, InMemorySaver())
    app = create_app(Deps(settings, store, graph))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def _parse_sse(body: str) -> list[tuple[str, object]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


async def test_health_and_repos(settings, store, toolkit):
    async with _client(settings, store, toolkit, ScriptedModel(responses=[])) as client:
        health = (await client.get("/health")).json()
        assert health["status"] == "ok"
        assert health["indexed_repos"] == 2
        assert health["chunks"] == sum(r["chunks"] for r in (await client.get("/api/repos")).json())


async def test_chat_streams_sources_tools_tokens_then_done(settings, store, toolkit):
    model = ScriptedModel(
        responses=[
            tool_call("list_issues", {"repo": "wildfire-feed"}, call_id="call_9"),
            AIMessage("One open issue: missing stations."),
        ]
    )
    async with _client(settings, store, toolkit, model) as client:
        response = await client.post(
            "/api/chat", json={"message": "Any open wildfire issues?", "thread_id": "abc-123"}
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "sources"
    assert names[-1] == "done"
    assert names.index("tool_start") < names.index("tool_end") < names.index("token")
    assert "error" not in names

    by_name = {name: data for name, data in events}
    assert by_name["sources"][0]["repo"] == "wildfire-feed"
    assert by_name["tool_start"] == {
        "id": "call_9",
        "name": "list_issues",
        "args": {"repo": "wildfire-feed"},
    }
    assert by_name["tool_end"] == {"id": "call_9", "name": "list_issues", "ok": True}
    assert by_name["done"] == {"thread_id": "abc-123"}

    tokens = [data["text"] for name, data in events if name == "token"]
    assert len(tokens) > 1  # streamed, not delivered as one block
    assert "".join(tokens) == "One open issue: missing stations."


async def test_failed_tool_is_flagged(settings, store, toolkit):
    model = ScriptedModel(
        responses=[
            tool_call("read_file", {"repo": "secret-plans", "path": "README.md"}),
            AIMessage("No access."),
        ]
    )
    async with _client(settings, store, toolkit, model) as client:
        response = await client.post("/api/chat", json={"message": "read the secret repo"})
    events = dict(_parse_sse(response.text))
    assert events["tool_end"]["ok"] is False
    assert len(events["done"]["thread_id"]) == 32  # server-generated thread id


async def test_model_failure_becomes_an_error_event(settings, store, toolkit):
    async with _client(settings, store, toolkit, ScriptedModel(responses=[], fail=True)) as client:
        response = await client.post("/api/chat", json={"message": "hello"})
    names = [name for name, _ in _parse_sse(response.text)]
    assert names[-1] == "error"
    assert "done" not in names


@pytest.mark.parametrize(
    "body",
    [{"message": ""}, {"message": "x" * 4001}, {"message": "hi", "thread_id": "bad id!"}, {}],
)
async def test_invalid_requests_are_rejected(settings, store, toolkit, body):
    async with _client(settings, store, toolkit, ScriptedModel(responses=[])) as client:
        assert (await client.post("/api/chat", json=body)).status_code == 422
