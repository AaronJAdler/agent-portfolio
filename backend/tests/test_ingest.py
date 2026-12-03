import httpx
from conftest import USER, github_handler

from repo_assistant.config import Settings
from repo_assistant.github_client import GitHubClient
from repo_assistant.ingest import decode_text, ingest_all, is_ingestable


def test_is_ingestable():
    assert is_ingestable("README.md")
    assert is_ingestable("src/app/main.py")
    assert is_ingestable("Dockerfile")
    assert is_ingestable("infra/main.tf")
    assert not is_ingestable("node_modules/x/index.js")
    assert not is_ingestable("frontend/package-lock.json")
    assert not is_ingestable("assets/logo.png")
    assert not is_ingestable("static/app.min.js")
    assert not is_ingestable("")


def test_decode_text_rejects_binary():
    assert decode_text(b"hello") == "hello"
    assert decode_text(b"\x00\x01binary") is None
    assert decode_text(b"\xff\xfe\xfa") is None


async def test_ingest_indexes_public_text_files_only(github, embedder, store, settings):
    reports = await ingest_all(github, embedder, store, settings)

    assert {r.repo for r in reports} == {"wildfire-feed", "payments-lakehouse"}
    assert set(await store.stats()) == {"wildfire-feed", "payments-lakehouse"}

    everything = await store.search(embedder.embed_query("anything"), k=100)
    paths = {(h.repo, h.path) for h in everything}
    assert ("wildfire-feed", "README.md") in paths
    assert ("wildfire-feed", "src/risk.py") in paths
    assert ("wildfire-feed", "(repository description)") in paths
    assert not any("node_modules" in p or p.endswith(".bin") for _, p in paths)

    readme = next(h for h in everything if h.path == "README.md" and h.repo == "wildfire-feed")
    assert readme.url == f"https://github.com/{USER}/wildfire-feed/blob/main/README.md"


async def test_reingest_is_idempotent_and_forgets_removed_repos(github, embedder, store, settings):
    await ingest_all(github, embedder, store, settings)
    before = await store.stats()
    await store.replace_repo("deleted-repo", [], [])
    from repo_assistant.chunking import Chunk

    stale = Chunk("deleted-repo", "README.md", 0, "old", "https://x")
    await store.replace_repo("deleted-repo", [stale], embedder.embed_documents(["old"]))

    await ingest_all(github, embedder, store, settings)
    assert await store.stats() == before


async def test_single_repo_ingest_leaves_others_alone(github, embedder, store, settings):
    await ingest_all(github, embedder, store, settings)
    reports = await ingest_all(github, embedder, store, settings, only=["Wildfire-Feed"])
    assert [r.repo for r in reports] == ["wildfire-feed"]
    assert set(await store.stats()) == {"wildfire-feed", "payments-lakehouse"}


async def test_private_repos_are_indexed_only_when_opted_in(embedder, store):
    settings = Settings(
        _env_file=None,
        github_user=USER,
        github_token="t",
        include_private=True,
        embedding_provider="hash",
    )
    client = GitHubClient(settings, transport=httpx.MockTransport(github_handler))
    await ingest_all(client, embedder, store, settings)
    assert "secret-plans" in await store.stats()
    await client.aclose()
