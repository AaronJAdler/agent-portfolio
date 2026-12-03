"""Vector stores: pgvector for real use, an in-memory one for tests."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from .chunking import Chunk


@dataclass(frozen=True)
class SearchHit:
    repo: str
    path: str
    chunk_index: int
    content: str
    url: str
    score: float


class VectorStore(Protocol):
    async def replace_repo(
        self, repo: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None: ...

    async def delete_repos_not_in(self, repos: list[str]) -> list[str]: ...

    async def search(
        self, embedding: list[float], k: int = 6, repo: str | None = None
    ) -> list[SearchHit]: ...

    async def stats(self) -> dict[str, int]: ...


def _vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in embedding) + "]"


class PgVectorStore:
    """Chunks and their embeddings in one Postgres table with an HNSW cosine index."""

    def __init__(self, pool: AsyncConnectionPool, dim: int) -> None:
        self._pool = pool
        self._dim = dim

    async def init_schema(self, reset: bool = False) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            if reset:
                await conn.execute("DROP TABLE IF EXISTS chunks")
            await conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS chunks (
                        id          bigserial PRIMARY KEY,
                        repo        text NOT NULL,
                        path        text NOT NULL,
                        chunk_index integer NOT NULL,
                        content     text NOT NULL,
                        url         text NOT NULL,
                        embedding   vector({dim}) NOT NULL,
                        UNIQUE (repo, path, chunk_index)
                    )
                    """
                ).format(dim=sql.Literal(self._dim))
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
                "ON chunks USING hnsw (embedding vector_cosine_ops)"
            )
            await conn.execute("CREATE INDEX IF NOT EXISTS chunks_repo_idx ON chunks (repo)")

            row = await (
                await conn.execute(
                    "SELECT atttypmod FROM pg_attribute "
                    "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
                )
            ).fetchone()
            if row and row[0] != self._dim:
                raise RuntimeError(
                    f"The chunks table stores {row[0]}-dimensional vectors but the configured "
                    f"embedder produces {self._dim}. Re-run ingestion with --reset."
                )

    async def replace_repo(
        self, repo: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute("DELETE FROM chunks WHERE repo = %s", (repo,))
            async with conn.cursor() as cur:
                await cur.executemany(
                    "INSERT INTO chunks (repo, path, chunk_index, content, url, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s::vector)",
                    [
                        (c.repo, c.path, c.chunk_index, c.content, c.url, _vector_literal(e))
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )

    async def delete_repos_not_in(self, repos: list[str]) -> list[str]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM chunks WHERE NOT (repo = ANY(%s)) RETURNING repo", (repos,)
            )
            return sorted({r[0] for r in await cur.fetchall()})

    async def search(
        self, embedding: list[float], k: int = 6, repo: str | None = None
    ) -> list[SearchHit]:
        literal = _vector_literal(embedding)
        where = sql.SQL("WHERE repo = %(repo)s") if repo else sql.SQL("")
        query = sql.SQL(
            "SELECT repo, path, chunk_index, content, url, "
            "1 - (embedding <=> %(q)s::vector) AS score "
            "FROM chunks {where} ORDER BY embedding <=> %(q)s::vector LIMIT %(k)s"
        ).format(where=where)
        async with self._pool.connection() as conn:
            cur = await conn.execute(query, {"q": literal, "k": k, "repo": repo})
            rows = await cur.fetchall()
        return [SearchHit(*row[:5], score=float(row[5])) for row in rows]

    async def stats(self) -> dict[str, int]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT repo, count(*) FROM chunks GROUP BY repo ORDER BY repo"
            )
            return {repo: count for repo, count in await cur.fetchall()}


class InMemoryVectorStore:
    """Brute-force cosine search. Same interface as PgVectorStore."""

    def __init__(self) -> None:
        self._rows: list[tuple[Chunk, np.ndarray]] = []

    async def replace_repo(
        self, repo: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")
        self._rows = [row for row in self._rows if row[0].repo != repo]
        self._rows += [
            (c, np.asarray(e, dtype=np.float32)) for c, e in zip(chunks, embeddings, strict=True)
        ]

    async def delete_repos_not_in(self, repos: list[str]) -> list[str]:
        removed = sorted({c.repo for c, _ in self._rows if c.repo not in repos})
        self._rows = [row for row in self._rows if row[0].repo in repos]
        return removed

    async def search(
        self, embedding: list[float], k: int = 6, repo: str | None = None
    ) -> list[SearchHit]:
        query = np.asarray(embedding, dtype=np.float32)
        qnorm = float(np.linalg.norm(query)) or 1.0
        scored: list[SearchHit] = []
        for chunk, vec in self._rows:
            if repo and chunk.repo != repo:
                continue
            denom = (float(np.linalg.norm(vec)) or 1.0) * qnorm
            scored.append(
                SearchHit(
                    chunk.repo,
                    chunk.path,
                    chunk.chunk_index,
                    chunk.content,
                    chunk.url,
                    score=float(vec @ query) / denom,
                )
            )
        return sorted(scored, key=lambda h: h.score, reverse=True)[:k]

    async def stats(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for chunk, _ in self._rows:
            counts[chunk.repo] = counts.get(chunk.repo, 0) + 1
        return dict(sorted(counts.items()))
