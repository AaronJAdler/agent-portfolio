"""PgVectorStore against a real Postgres with pgvector."""

import pytest
from psycopg_pool import AsyncConnectionPool

from repo_assistant.chunking import Chunk
from repo_assistant.embeddings import HashEmbedder
from repo_assistant.vectorstore import PgVectorStore


@pytest.fixture
async def pg_store(database_url):
    async with AsyncConnectionPool(database_url, open=False, min_size=1, max_size=2) as pool:
        store = PgVectorStore(pool, dim=384)
        await store.init_schema(reset=True)
        yield store


def _chunks(repo: str, texts: list[str]) -> list[Chunk]:
    return [
        Chunk(repo, f"doc{i}.md", 0, text, f"https://example.test/{repo}/doc{i}.md")
        for i, text in enumerate(texts)
    ]


async def test_search_ranks_by_similarity_and_filters_by_repo(pg_store):
    embedder = HashEmbedder()
    fire = _chunks("fire", ["wildfire risk scores for California counties", "weather stations"])
    pay = _chunks("pay", ["card payment fraud detection on Databricks"])
    await pg_store.replace_repo("fire", fire, embedder.embed_documents([c.content for c in fire]))
    await pg_store.replace_repo("pay", pay, embedder.embed_documents([c.content for c in pay]))

    hits = await pg_store.search(embedder.embed_query("wildfire risk in California"), k=3)
    assert len(hits) == 3
    assert (hits[0].repo, hits[0].path) == ("fire", "doc0.md")
    assert hits[0].score > hits[1].score >= hits[2].score
    assert hits[0].url == "https://example.test/fire/doc0.md"

    only_pay = await pg_store.search(
        embedder.embed_query("wildfire risk in California"), k=3, repo="pay"
    )
    assert [h.repo for h in only_pay] == ["pay"]


async def test_replace_is_idempotent_and_stats_count_chunks(pg_store):
    embedder = HashEmbedder()
    chunks = _chunks("fire", ["one", "two", "three"])
    vectors = embedder.embed_documents([c.content for c in chunks])
    await pg_store.replace_repo("fire", chunks, vectors)
    await pg_store.replace_repo("fire", chunks[:2], vectors[:2])
    assert await pg_store.stats() == {"fire": 2}

    with pytest.raises(ValueError):
        await pg_store.replace_repo("fire", chunks, vectors[:1])
    assert await pg_store.stats() == {"fire": 2}


async def test_delete_repos_not_in(pg_store):
    embedder = HashEmbedder()
    for repo in ("keep", "drop"):
        chunks = _chunks(repo, ["text"])
        await pg_store.replace_repo(repo, chunks, embedder.embed_documents(["text"]))
    assert await pg_store.delete_repos_not_in(["keep"]) == ["drop"]
    assert await pg_store.stats() == {"keep": 1}
    assert await pg_store.delete_repos_not_in([]) == ["keep"]
    assert await pg_store.stats() == {}


async def test_dimension_mismatch_is_reported(database_url):
    async with AsyncConnectionPool(database_url, open=False, min_size=1, max_size=2) as pool:
        await PgVectorStore(pool, dim=384).init_schema(reset=True)
        with pytest.raises(RuntimeError, match="--reset"):
            await PgVectorStore(pool, dim=768).init_schema()
        await PgVectorStore(pool, dim=768).init_schema(reset=True)
