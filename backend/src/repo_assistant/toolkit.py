"""The assistant's tools, written once as plain async methods.

`as_langchain_tools()` hands them to the LangGraph agent in-process, and
`mcp_server.py` exposes the very same methods over MCP for other clients.
Every tool is read-only and limited to the configured user's repositories.
"""

import asyncio
import functools
from collections.abc import Awaitable, Callable

from langchain_core.tools import BaseTool, StructuredTool

from .embeddings import Embedder
from .github_client import GitHubClient, GitHubError
from .vectorstore import SearchHit, VectorStore

MAX_FILE_CHARS = 12_000


def format_hits(hits: list[SearchHit]) -> str:
    if not hits:
        return "No matching content in the index."
    return "\n\n".join(
        f"[{i}] {hit.repo}/{hit.path} (score {hit.score:.2f})\n{hit.url}\n{hit.content}"
        for i, hit in enumerate(hits, start=1)
    )


class RepoToolkit:
    def __init__(
        self, store: VectorStore, embedder: Embedder, github: GitHubClient, retrieval_k: int = 6
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._github = github
        self._k = retrieval_k

    async def retrieve(self, query: str, repo: str | None = None) -> list[SearchHit]:
        embedding = await asyncio.to_thread(self._embedder.embed_query, query)
        return await self._store.search(embedding, k=self._k, repo=repo or None)

    async def search_code_and_docs(self, query: str, repo: str | None = None) -> str:
        """Semantic search over the indexed READMEs, docs and source files.

        Args:
            query: What to look for, in natural language or code terms.
            repo: Optional repository name to restrict the search to.
        """
        return format_hits(await self.retrieve(query, repo))

    async def list_repositories(self) -> str:
        """List the user's repositories with language, description and last update."""
        repos = await self._github.list_repos()
        if not repos:
            return "No repositories visible."
        return "\n".join(
            f"- {r.name} [{r.language or 'n/a'}]"
            f"{' (private)' if r.private else ''}{' (archived)' if r.archived else ''}"
            f" updated {r.updated_at[:10]}: {r.description or 'no description'}"
            for r in repos
        )

    async def read_file(self, repo: str, path: str) -> str:
        """Read one file (or list one directory) from a repository's default branch.

        Args:
            repo: Repository name, without the owner.
            path: Path inside the repository, e.g. "src/app/main.py" or "docs".
        """
        text = await self._github.read_file(repo, path)
        if len(text) > MAX_FILE_CHARS:
            text = text[:MAX_FILE_CHARS] + f"\n... [truncated at {MAX_FILE_CHARS} characters]"
        return text

    async def list_recent_commits(self, repo: str, limit: int = 10) -> str:
        """Show the most recent commits on a repository's default branch.

        Args:
            repo: Repository name, without the owner.
            limit: How many commits to return (1-30).
        """
        commits = await self._github.list_commits(repo, limit)
        if not commits:
            return "No commits found."
        return "\n".join(
            f"- {c['date'][:10]} {c['sha']} {c['author']}: {c['message']}" for c in commits
        )

    async def list_issues(self, repo: str, state: str = "open") -> str:
        """List issues and pull requests on a repository.

        Args:
            repo: Repository name, without the owner.
            state: "open", "closed" or "all".
        """
        issues = await self._github.list_issues(repo, state)
        if not issues:
            return f"No {state} issues or pull requests."
        return "\n".join(
            f"- #{i['number']} [{i['kind']}, {i['state']}] {i['title']} ({i['url']})"
            for i in issues
        )

    def methods(self) -> list[Callable[..., Awaitable[str]]]:
        return [
            self.search_code_and_docs,
            self.list_repositories,
            self.read_file,
            self.list_recent_commits,
            self.list_issues,
        ]

    def as_langchain_tools(self) -> list[BaseTool]:
        return [
            StructuredTool.from_function(
                coroutine=report_errors(method),
                name=method.__name__,
                parse_docstring=True,  # summary -> description, Args -> parameter docs
            )
            for method in self.methods()
        ]


def summary(method: Callable[..., Awaitable[str]]) -> str:
    """First paragraph of a tool's docstring."""
    return (method.__doc__ or "").strip().split("\n\n", 1)[0].strip()


def report_errors(method: Callable[..., Awaitable[str]]) -> Callable[..., Awaitable[str]]:
    """Turn expected GitHub failures into a message the model can react to."""

    @functools.wraps(method)
    async def wrapper(*args: object, **kwargs: object) -> str:
        try:
            return await method(*args, **kwargs)
        except GitHubError as exc:
            return f"Error: {exc}"

    return wrapper
