"""Ingestion: GitHub repos -> files -> chunks -> embeddings -> vector store.

Run with:  python -m repo_assistant.ingest [--reset] [--repo NAME ...]
"""

import argparse
import asyncio
import logging
from dataclasses import dataclass
from pathlib import PurePosixPath

from psycopg_pool import AsyncConnectionPool

from .chunking import Chunk, chunk_file
from .config import Settings, get_settings
from .embeddings import Embedder, build_embedder
from .github_client import GitHubClient, RepoInfo, build_cache
from .vectorstore import PgVectorStore, VectorStore

log = logging.getLogger("repo_assistant.ingest")

TEXT_EXTENSIONS = {
    ".md", ".mdx", ".rst", ".txt",
    ".py", ".sql",
    ".ts", ".tsx", ".js", ".jsx", ".mjs", ".html", ".css", ".scss",
    ".cs", ".csproj", ".kt", ".kts", ".java", ".go", ".rs", ".sh", ".ps1",
    ".yml", ".yaml", ".toml", ".tf", ".bicep", ".json", ".xml", ".gradle",
}  # fmt: skip
TEXT_FILENAMES = {"dockerfile", "makefile", "license", ".env.example", "procfile"}
SKIP_DIRS = {
    "node_modules", "dist", "build", "out", "target", "bin", "obj", "vendor",
    ".git", ".next", ".venv", "venv", "__pycache__", ".idea", ".vscode",
    "coverage", ".terraform",
}  # fmt: skip
SKIP_FILENAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "uv.lock", "poetry.lock",
    "cargo.lock", "gradle-wrapper.properties",
}  # fmt: skip


@dataclass(frozen=True)
class IngestReport:
    repo: str
    files: int
    chunks: int


def is_ingestable(path: str) -> bool:
    parts = PurePosixPath(path).parts
    if not parts:
        return False
    if any(part.lower() in SKIP_DIRS for part in parts[:-1]):
        return False
    name = parts[-1].lower()
    if name in SKIP_FILENAMES or name.endswith((".min.js", ".min.css", ".map")):
        return False
    return name in TEXT_FILENAMES or PurePosixPath(name).suffix in TEXT_EXTENSIONS


def _priority(path: str) -> tuple[int, int, str]:
    """READMEs first, then docs, then shallow files: what survives the per-repo cap."""
    lower = path.lower()
    if lower.startswith("readme"):
        rank = 0
    elif lower.endswith((".md", ".mdx", ".rst")):
        rank = 1
    else:
        rank = 2
    return (rank, path.count("/"), lower)


def decode_text(data: bytes) -> str | None:
    if b"\x00" in data[:8000]:
        return None  # binary
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def build_chunks(
    repo: RepoInfo, user: str, files: list[tuple[str, bytes]], settings: Settings
) -> tuple[list[Chunk], int]:
    selected = sorted((p for p, _ in files if is_ingestable(p)), key=_priority)
    selected = selected[: settings.max_files_per_repo]
    contents = dict(files)

    chunks: list[Chunk] = []
    file_count = 0
    if repo.description:
        chunks.append(
            Chunk(
                repo=repo.name,
                path="(repository description)",
                chunk_index=0,
                content=f"{repo.name}: {repo.description} (primary language: {repo.language})",
                url=repo.html_url,
            )
        )
    for path in selected:
        text = decode_text(contents[path])
        if not text or not text.strip():
            continue
        url = f"https://github.com/{user}/{repo.name}/blob/{repo.default_branch}/{path}"
        file_chunks = chunk_file(repo.name, path, text, url, settings.chunk_chars)
        if file_chunks:
            file_count += 1
            chunks.extend(file_chunks)
    return chunks, file_count


async def ingest_repo(
    repo: RepoInfo,
    github: GitHubClient,
    embedder: Embedder,
    store: VectorStore,
    settings: Settings,
) -> IngestReport:
    files = await github.download_files(repo, max_file_bytes=settings.max_file_bytes)
    chunks, file_count = build_chunks(repo, github.user, files, settings)
    # Embedding is CPU-bound; keep the event loop free.
    embeddings = await asyncio.to_thread(
        embedder.embed_documents, [c.embedding_text for c in chunks]
    )
    await store.replace_repo(repo.name, chunks, embeddings)
    return IngestReport(repo=repo.name, files=file_count, chunks=len(chunks))


async def ingest_all(
    github: GitHubClient,
    embedder: Embedder,
    store: VectorStore,
    settings: Settings,
    only: list[str] | None = None,
) -> list[IngestReport]:
    repos = [r for r in await github.list_repos() if not r.fork]
    if only:
        wanted = {name.lower() for name in only}
        repos = [r for r in repos if r.name.lower() in wanted]
    else:
        # A full run also forgets repos that were deleted or made private.
        for name in await store.delete_repos_not_in([r.name for r in repos]):
            log.info("removed %s (no longer visible)", name)

    reports = []
    for repo in repos:
        report = await ingest_repo(repo, github, embedder, store, settings)
        log.info("%-40s %4d files %5d chunks", report.repo, report.files, report.chunks)
        reports.append(report)
    return reports


async def _main(args: argparse.Namespace) -> None:
    settings = get_settings()
    embedder = build_embedder(settings)
    github = GitHubClient(settings, cache=build_cache(settings))
    async with AsyncConnectionPool(
        settings.database_url, open=False, min_size=1, max_size=4
    ) as pool:
        store = PgVectorStore(pool, embedder.dim)
        await store.init_schema(reset=args.reset)
        try:
            reports = await ingest_all(github, embedder, store, settings, only=args.repo)
        finally:
            await github.aclose()
    total = sum(r.chunks for r in reports)
    log.info("done: %d repos, %d chunks", len(reports), total)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a GitHub user's repositories")
    parser.add_argument("--reset", action="store_true", help="drop and recreate the chunks table")
    parser.add_argument("--repo", action="append", help="only ingest this repo (repeatable)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # psycopg's async driver needs a selector event loop (matters on Windows).
    asyncio.run(_main(args), loop_factory=asyncio.SelectorEventLoop)


if __name__ == "__main__":
    main()
