"""Expose the assistant's tools over MCP (stdio).

    python -m repo_assistant.mcp_server

Point any MCP client (Claude Desktop, Claude Code, ...) at that command and it
gets the same read-only repo tools the LangGraph agent uses.
"""

import asyncio

from mcp.server.mcpserver import MCPServer
from psycopg_pool import AsyncConnectionPool

from .config import get_settings
from .embeddings import build_embedder
from .github_client import GitHubClient, build_cache
from .toolkit import RepoToolkit, report_errors, summary
from .vectorstore import PgVectorStore


def build_server(toolkit: RepoToolkit, github_user: str) -> MCPServer:
    server = MCPServer(
        "repo-assistant",
        instructions=(
            f"Read-only tools over {github_user}'s GitHub repositories: semantic search of "
            "indexed code and docs, plus live file, commit and issue lookups."
        ),
    )
    for method in toolkit.methods():
        server.add_tool(report_errors(method), name=method.__name__, description=summary(method))
    return server


async def _main() -> None:
    settings = get_settings()
    embedder = build_embedder(settings)
    github = GitHubClient(settings, cache=build_cache(settings))
    async with AsyncConnectionPool(
        settings.database_url, open=False, min_size=1, max_size=4
    ) as pool:
        store = PgVectorStore(pool, embedder.dim)
        await store.init_schema()
        toolkit = RepoToolkit(store, embedder, github, settings.retrieval_k)
        try:
            await build_server(toolkit, settings.github_user).run_stdio_async()
        finally:
            await github.aclose()


def main() -> None:
    asyncio.run(_main(), loop_factory=asyncio.SelectorEventLoop)


if __name__ == "__main__":
    main()
