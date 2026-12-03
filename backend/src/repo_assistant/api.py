"""FastAPI app: health, indexed repos, and a streaming chat endpoint (SSE)."""

import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from .agent import build_graph, build_model
from .config import Settings, get_settings
from .embeddings import build_embedder
from .github_client import GitHubClient, build_cache
from .observability import build_callbacks
from .toolkit import RepoToolkit
from .vectorstore import PgVectorStore, VectorStore

log = logging.getLogger("repo_assistant.api")

RECURSION_LIMIT = 16  # caps the agent <-> tools loop at roughly seven tool rounds


@dataclass
class Deps:
    """Everything a request needs. Tests build one of these with fakes."""

    settings: Settings
    store: VectorStore
    graph: CompiledStateGraph
    callbacks: list[Any] = field(default_factory=list)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def chat_events(deps: Deps, message: str, thread_id: str) -> AsyncIterator[str]:
    """Run one turn of the graph and translate its stream into SSE events.

    Events: sources, token, tool_start, tool_end, then exactly one of done / error.
    """
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
        "callbacks": deps.callbacks,
    }
    try:
        async for mode, payload in deps.graph.astream(
            {"messages": [HumanMessage(message)]}, config, stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                chunk, meta = payload
                if (
                    meta.get("langgraph_node") == "agent"
                    and isinstance(chunk, AIMessage)
                    and chunk.text
                ):
                    yield sse("token", {"text": chunk.text})
                continue
            for node, update in payload.items():
                if not update:
                    continue
                if node == "build_context":
                    yield sse("sources", update.get("sources", []))
                elif node == "agent":
                    for call in update["messages"][-1].tool_calls:
                        yield sse(
                            "tool_start",
                            {"id": call["id"], "name": call["name"], "args": call["args"]},
                        )
                elif node == "tools":
                    for msg in update["messages"]:
                        if isinstance(msg, ToolMessage):
                            yield sse(
                                "tool_end",
                                {
                                    "id": msg.tool_call_id,
                                    "name": msg.name,
                                    "ok": msg.status != "error"
                                    and not str(msg.content).startswith("Error:"),
                                },
                            )
        yield sse("done", {"thread_id": thread_id})
    except GraphRecursionError:
        yield sse("error", {"message": "The agent needed too many steps. Try a narrower question."})
    except Exception:
        log.exception("chat turn failed")
        yield sse(
            "error",
            {"message": "The request failed. Check ANTHROPIC_API_KEY and the API logs."},
        )


@asynccontextmanager
async def _production_deps(settings: Settings) -> AsyncIterator[Deps]:
    if not settings.anthropic_api_key:
        log.warning("ANTHROPIC_API_KEY is not set: chat requests will fail")
    async with AsyncExitStack() as stack:
        embedder = build_embedder(settings)

        store_pool = await stack.enter_async_context(
            AsyncConnectionPool(settings.database_url, open=False, min_size=1, max_size=5)
        )
        store = PgVectorStore(store_pool, embedder.dim)
        await store.init_schema()

        # The checkpointer keeps each thread's conversation in Postgres.
        saver_pool = await stack.enter_async_context(
            AsyncConnectionPool(
                settings.database_url,
                open=False,
                min_size=1,
                max_size=5,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            )
        )
        checkpointer = AsyncPostgresSaver(saver_pool)
        await checkpointer.setup()

        github = GitHubClient(settings, cache=build_cache(settings))
        stack.push_async_callback(github.aclose)

        toolkit = RepoToolkit(store, embedder, github, settings.retrieval_k)
        graph = build_graph(build_model(settings), toolkit, settings.github_user, checkpointer)
        yield Deps(settings, store, graph, build_callbacks(settings))


def create_app(deps: Deps | None = None) -> FastAPI:
    settings = deps.settings if deps else get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if deps is not None:
            yield
            return
        async with _production_deps(settings) as built:
            app.state.deps = built
            yield

    app = FastAPI(title="Repo Assistant", version="0.1.0", lifespan=lifespan)
    if deps is not None:
        app.state.deps = deps
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        stats = await request.app.state.deps.store.stats()
        return {
            "status": "ok",
            "github_user": settings.github_user,
            "model": settings.anthropic_model,
            "indexed_repos": len(stats),
            "chunks": sum(stats.values()),
        }

    @app.get("/api/repos")
    async def repos(request: Request) -> list[dict[str, Any]]:
        stats = await request.app.state.deps.store.stats()
        return [{"name": name, "chunks": count} for name, count in stats.items()]

    @app.post("/api/chat")
    async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
        thread_id = body.thread_id or uuid.uuid4().hex
        return StreamingResponse(
            chat_events(request.app.state.deps, body.message.strip(), thread_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
