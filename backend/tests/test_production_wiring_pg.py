"""The real wiring (pgvector store + Postgres checkpointer), with only the model faked."""

import json

from fakes import ScriptedModel
from langchain_core.messages import AIMessage
from psycopg_pool import AsyncConnectionPool

from repo_assistant import api
from repo_assistant.chunking import Chunk
from repo_assistant.config import Settings
from repo_assistant.embeddings import HashEmbedder
from repo_assistant.vectorstore import PgVectorStore


def _events(chunks: list[str]) -> list[tuple[str, object]]:
    out = []
    for chunk in chunks:
        event, data = chunk.strip().split("\n")
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


async def test_chat_turns_persist_in_postgres(database_url, monkeypatch):
    embedder = HashEmbedder()
    async with AsyncConnectionPool(database_url, open=False, min_size=1, max_size=2) as pool:
        store = PgVectorStore(pool, embedder.dim)
        await store.init_schema(reset=True)
        chunk = Chunk(
            "lakehouse", "README.md", 0, "Delta Lake medallion tables", "https://x/readme"
        )
        await store.replace_repo("lakehouse", [chunk], embedder.embed_documents([chunk.content]))

    settings = Settings(
        _env_file=None,
        database_url=database_url,
        embedding_provider="hash",
        anthropic_api_key="unused",
        redis_url=None,
    )
    model = ScriptedModel(responses=[AIMessage("Bronze, silver, gold."), AIMessage("Yes.")])
    monkeypatch.setattr(api, "build_model", lambda _settings: model)

    # First "process": one turn.
    async with api._production_deps(settings) as deps:
        first = _events(
            [e async for e in api.chat_events(deps, "What does the medallion look like?", "t-1")]
        )
    assert first[0] == (
        "sources",
        [
            {
                "repo": "lakehouse",
                "path": "README.md",
                "url": "https://x/readme",
                "score": first[0][1][0]["score"],
            }
        ],
    )
    assert first[-1] == ("done", {"thread_id": "t-1"})

    # Second "process": the conversation is still there because it lives in Postgres.
    async with api._production_deps(settings) as deps:
        second = _events([e async for e in api.chat_events(deps, "Is it on Delta?", "t-1")])
        assert (await deps.store.stats()) == {"lakehouse": 1}
    assert second[-1][0] == "done"
    history = [m.content for m in model.seen[1][1:]]
    assert history == [
        "What does the medallion look like?",
        "Bronze, silver, gold.",
        "Is it on Delta?",
    ]
