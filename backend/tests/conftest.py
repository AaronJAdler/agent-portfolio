import io
import os
import tarfile

import httpx
import pytest

from repo_assistant.config import Settings
from repo_assistant.embeddings import HashEmbedder
from repo_assistant.github_client import GitHubClient
from repo_assistant.toolkit import RepoToolkit
from repo_assistant.vectorstore import InMemoryVectorStore

USER = "octo"

REPOS = {
    "wildfire-feed": {
        "description": "Daily wildfire risk feed for California counties",
        "language": "Python",
        "private": False,
        "files": {
            "README.md": (
                "# Wildfire Feed\n\nA daily pipeline that scores wildfire risk for California "
                "counties using weather station data and vegetation dryness.\n\n"
                "## Stack\n\nPython, DuckDB and GitHub Actions on a nightly schedule."
            ),
            "src/risk.py": "def risk_score(humidity, wind):\n    return wind * (100 - humidity)\n",
            "node_modules/junk/index.js": "module.exports = 1",
            "data/blob.bin": b"\x00\x01\x02binary",
        },
    },
    "payments-lakehouse": {
        "description": "Card payments lakehouse on Databricks",
        "language": "Python",
        "private": False,
        "files": {
            "README.md": (
                "# Payments Lakehouse\n\nMedallion architecture (bronze, silver, gold) for card "
                "payment transactions on Azure Databricks with Delta Lake.\n\n"
                "## Fraud features\n\nRolling merchant velocity windows feed a fraud model."
            ),
        },
    },
    "secret-plans": {
        "description": "Private notes",
        "language": "Markdown",
        "private": True,
        "files": {"README.md": "# Secret\n\nThe launch code is swordfish."},
    },
}


def _tarball(repo: str) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path, content in REPOS[repo]["files"].items():
            data = content if isinstance(content, bytes) else content.encode()
            info = tarfile.TarInfo(f"{USER}-{repo}-abc123/{path}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _repo_json(name: str) -> dict:
    meta = REPOS[name]
    return {
        "name": name,
        "owner": {"login": USER},
        "description": meta["description"],
        "language": meta["language"],
        "default_branch": "main",
        "private": meta["private"],
        "html_url": f"https://github.com/{USER}/{name}",
        "updated_at": "2026-01-02T03:04:05Z",
        "archived": False,
        "fork": False,
    }


def github_handler(request: httpx.Request) -> httpx.Response:
    """A tiny fake of the GitHub REST endpoints the client uses."""
    path = request.url.path
    authed = "authorization" in request.headers
    if path == f"/users/{USER}/repos":
        return httpx.Response(
            200, json=[_repo_json(n) for n, m in REPOS.items() if not m["private"]]
        )
    if path == "/user/repos":
        if not authed:
            return httpx.Response(401, json={"message": "Requires authentication"})
        return httpx.Response(200, json=[_repo_json(n) for n in REPOS])
    parts = path.strip("/").split("/")
    if len(parts) >= 4 and parts[0] == "repos" and parts[1] == USER and parts[2] in REPOS:
        repo, rest = parts[2], parts[3:]
        if REPOS[repo]["private"] and not authed:
            return httpx.Response(404, json={"message": "Not Found"})
        if rest[0] == "tarball":
            return httpx.Response(200, content=_tarball(repo))
        if rest[0] == "commits":
            return httpx.Response(
                200,
                json=[
                    {
                        "sha": "0123456789abcdef",
                        "commit": {
                            "author": {"name": "Octo", "date": "2026-01-02T03:04:05Z"},
                            "message": "Add risk scoring\n\nLonger body",
                        },
                    }
                ],
            )
        if rest[0] == "issues":
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 7,
                        "title": "Handle missing stations",
                        "state": "open",
                        "html_url": f"https://github.com/{USER}/{repo}/issues/7",
                    }
                ],
            )
        if rest[0] == "contents":
            import base64

            file_path = "/".join(rest[1:])
            content = REPOS[repo]["files"].get(file_path)
            if content is None:
                return httpx.Response(404, json={"message": "Not Found"})
            data = content if isinstance(content, bytes) else content.encode()
            return httpx.Response(
                200, json={"encoding": "base64", "content": base64.b64encode(data).decode()}
            )
    return httpx.Response(404, json={"message": "Not Found"})


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        github_user=USER,
        github_token=None,
        embedding_provider="hash",
        anthropic_api_key="test-key",
        retrieval_k=4,
    )


@pytest.fixture
async def github(settings):
    client = GitHubClient(settings, transport=httpx.MockTransport(github_handler))
    yield client
    await client.aclose()


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture
async def toolkit(store, embedder, github, settings):
    from repo_assistant.ingest import ingest_all

    await ingest_all(github, embedder, store, settings)
    return RepoToolkit(store, embedder, github, settings.retrieval_k)


@pytest.fixture(scope="session")
def database_url():
    """A Postgres with pgvector: TEST_DATABASE_URL if set, else an embedded pgserver."""
    url = os.environ.get("TEST_DATABASE_URL")
    if url:
        yield url
        return
    pgserver = pytest.importorskip("pgserver", reason="set TEST_DATABASE_URL or install pgserver")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        server = pgserver.get_server(tmp)
        try:
            yield server.get_uri()
        finally:
            server.cleanup()
