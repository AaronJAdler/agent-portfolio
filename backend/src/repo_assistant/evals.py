"""Retrieval evals against a golden set.

    python -m repo_assistant.evals --golden evals/golden.jsonl

Each line of the golden file is {"question": ..., "expected_repo": ...}.
Reports hit rate@k (is the right repo anywhere in the top k?) and MRR
(how high does it rank?), and exits non-zero below --min-hit-rate so it can
gate CI or a re-index.
"""

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from psycopg_pool import AsyncConnectionPool

from .config import get_settings
from .embeddings import build_embedder
from .github_client import GitHubClient
from .toolkit import RepoToolkit
from .vectorstore import PgVectorStore


@dataclass(frozen=True)
class CaseResult:
    question: str
    expected_repo: str
    rank: int | None  # 1-based rank of the first chunk from the expected repo
    top_repo: str | None


@dataclass(frozen=True)
class EvalSummary:
    results: list[CaseResult]

    @property
    def hit_rate(self) -> float:
        return sum(r.rank is not None for r in self.results) / len(self.results)

    @property
    def mrr(self) -> float:
        return sum(1 / r.rank for r in self.results if r.rank) / len(self.results)


def load_golden(path: Path) -> list[dict[str, str]]:
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not cases:
        raise ValueError(f"{path} has no eval cases")
    return cases


async def score_retrieval(cases: list[dict[str, str]], toolkit: RepoToolkit) -> EvalSummary:
    results = []
    for case in cases:
        hits = await toolkit.retrieve(case["question"])
        expected = case["expected_repo"].lower()
        rank = next((i for i, h in enumerate(hits, start=1) if h.repo.lower() == expected), None)
        results.append(
            CaseResult(
                case["question"], case["expected_repo"], rank, hits[0].repo if hits else None
            )
        )
    return EvalSummary(results)


async def _main(args: argparse.Namespace) -> int:
    settings = get_settings()
    embedder = build_embedder(settings)
    github = GitHubClient(settings)  # required by the toolkit, unused for retrieval
    async with AsyncConnectionPool(
        settings.database_url, open=False, min_size=1, max_size=2
    ) as pool:
        store = PgVectorStore(pool, embedder.dim)
        await store.init_schema()
        toolkit = RepoToolkit(store, embedder, github, retrieval_k=args.k)
        summary = await score_retrieval(load_golden(Path(args.golden)), toolkit)
    await github.aclose()

    for r in summary.results:
        mark = f"rank {r.rank}" if r.rank else f"MISS (top: {r.top_repo})"
        print(f"{mark:<28} {r.expected_repo:<32} {r.question}")
    print(f"\nhit rate@{args.k}: {summary.hit_rate:.0%}   MRR: {summary.mrr:.2f}")
    return 0 if summary.hit_rate >= args.min_hit_rate else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Score retrieval against a golden set")
    parser.add_argument("--golden", default="evals/golden.jsonl")
    parser.add_argument("-k", type=int, default=6)
    parser.add_argument("--min-hit-rate", type=float, default=0.8)
    args = parser.parse_args()
    sys.exit(asyncio.run(_main(args), loop_factory=asyncio.SelectorEventLoop))


if __name__ == "__main__":
    main()
