# Repo Assistant

An agentic RAG application that answers questions about a GitHub user's repositories.
Ask "which of my projects use Databricks?" or "what changed recently in wildfire-risk-feed?"
and a LangGraph agent answers from an index of your code and docs, calling live GitHub tools
when it needs fresher data.

It is a small, complete walk through the standard agentic application stack, with one
concrete choice per layer:

| Layer | What this repo uses | Where |
| --- | --- | --- |
| Frontend | Next.js 16 + React 19, streaming chat UI | `frontend/` |
| Agent orchestration | LangGraph state graph: retrieve, then a model/tool loop | `backend/src/repo_assistant/agent.py` |
| Knowledge (RAG) | Repo tarballs → chunks → local embeddings → pgvector | `ingest.py`, `chunking.py`, `embeddings.py`, `vectorstore.py` |
| Memory | Per-thread conversation state in Postgres (LangGraph checkpointer) | `api.py` |
| Model | Claude through `langchain-anthropic` | `agent.py` |
| Tools (MCP) | Five read-only repo tools, used by the agent and also served over MCP | `toolkit.py`, `mcp_server.py` |
| Data layer | Postgres + pgvector, Redis cache for GitHub responses | `vectorstore.py`, `github_client.py` |
| Observability and evals | Optional Langfuse tracing, retrieval evals (hit rate, MRR) | `observability.py`, `evals.py` |
| Deployment | Docker Compose, GitHub Actions CI | `docker-compose.yml`, `.github/workflows/ci.yml` |

```mermaid
flowchart TD
    U[User] --> W[Next.js chat UI]
    W -- "POST /api/chat (SSE)" --> A[FastAPI]
    A --> G

    subgraph G[LangGraph agent]
        C[build_context<br/>retrieve top-k chunks] --> M[agent<br/>Claude + tools]
        M -- tool calls --> T[tools]
        T --> M
    end

    C --> V[(Postgres + pgvector)]
    T --> V
    T --> GH[GitHub REST API]
    GH -.cache.-> R[(Redis)]
    G -. checkpoints .-> V
    G -. traces .-> L[Langfuse]

    I[ingest CLI] --> GH
    I --> V
```

## Quick start (Docker)

You need Docker Desktop and an [Anthropic API key](https://console.anthropic.com/).
Commands work as written in PowerShell.

```powershell
git clone https://github.com/AaronJAdler/agent-portfolio.git
cd agent-portfolio
Copy-Item .env.example .env      # then put your ANTHROPIC_API_KEY in .env

docker compose up -d --build

# Index the repositories of GITHUB_USER (re-run whenever you want to refresh)
docker compose run --rm api python -m repo_assistant.ingest
```

Open http://localhost:3000.

The first start downloads a small embedding model (`BAAI/bge-small-en-v1.5`), which is cached
in a Docker volume. Embeddings run locally on CPU, so the only paid API is Claude.

## How a question is answered

1. The UI posts the message and a thread id to `POST /api/chat` and reads server-sent events.
2. `build_context` embeds the question and pulls the closest chunks from pgvector. These are
   sent to the UI as sources and placed in the system prompt.
3. The `agent` node calls Claude with the conversation and five tools bound. Claude either
   answers or asks for tools.
4. The `tools` node runs the calls and loops back to the agent, up to a step limit.
5. Tokens, tool activity and the final answer stream to the browser. The turn is checkpointed
   in Postgres, so follow-up questions in the same thread have the earlier context.

The tools:

| Tool | Source | Purpose |
| --- | --- | --- |
| `search_code_and_docs` | pgvector | Semantic search, optionally limited to one repo |
| `list_repositories` | GitHub | Names, languages, descriptions, last update |
| `read_file` | GitHub | Current contents of a file or directory listing |
| `list_recent_commits` | GitHub | Latest commits on the default branch |
| `list_issues` | GitHub | Open or closed issues and pull requests |

## Configuration

Everything is set in `.env` (see `.env.example`).

| Variable | Default | Notes |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | none | Required for chat |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Any Claude model id |
| `GITHUB_USER` | `AaronJAdler` | Whose repos to index |
| `GITHUB_TOKEN` | none | Optional. Raises the rate limit, required for private repos |
| `INCLUDE_PRIVATE` | `false` | Private repos are indexed only when this is true and a token is set |
| `EMBEDDING_PROVIDER` | `fastembed` | `hash` is a dependency-free baseline used by the tests |
| `RETRIEVAL_K` | `6` | Chunks retrieved per question |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | none | Set both to turn tracing on |

Changing the embedding model changes the vector size: re-run ingestion with `--reset`.

## Running without Docker

Run only Postgres and Redis in Docker and the code on your machine:

```powershell
docker compose up -d db redis

cd backend
uv sync
uv run python -m repo_assistant.ingest
uv run python -m repo_assistant.serve     # http://localhost:8000

cd ..\frontend
npm install
npm run dev                               # http://localhost:3000
```

Both entry points start on a selector event loop, which the async Postgres driver needs on
Windows.

## Tests and evals

```powershell
cd backend
uv run pytest
uv run ruff check .
```

The tests use a scripted model and a fake GitHub API, so they need no keys or network. Tests
that need Postgres use `TEST_DATABASE_URL` if set (CI starts a pgvector container), fall back
to an embedded server if `pgserver` is installed, and are skipped otherwise.

Retrieval quality is measured against a golden set of question → expected repo pairs:

```powershell
docker compose run --rm api python -m repo_assistant.evals
```

It prints the rank of the expected repo for each question, plus hit rate@k and MRR, and exits
non-zero below `--min-hit-rate` (default 0.8). `backend/evals/golden.jsonl` is a starter set;
add the questions you care about.

## Using the tools from another MCP client

The same tools are available over MCP (stdio). For example, in Claude Desktop's config:

```json
{
  "mcpServers": {
    "repo-assistant": {
      "command": "uv",
      "args": ["run", "--directory", "C:\\path\\to\\agent-portfolio\\backend",
               "python", "-m", "repo_assistant.mcp_server"]
    }
  }
}
```

The database must be running and indexed.

## Security notes

- Every tool is read-only and can only reach repositories owned by `GITHUB_USER`. Private
  repositories are refused unless explicitly enabled, even if the token could read them.
- Repository content is untrusted input. The system prompt tells the model to treat retrieved
  text as data, and no tool can write anywhere, which limits what a prompt injection in a
  README could do.
- The API has no authentication and every question spends Anthropic credits. Compose binds all
  ports to `127.0.0.1`. Put authentication and rate limiting in front of it before exposing it.

## Ideas for extending it

- Answer-quality evals (faithfulness, relevance) with RAGAS or Langfuse datasets, next to the
  retrieval evals.
- Hybrid search: combine pgvector with Postgres full-text search.
- Incremental ingestion driven by GitHub webhooks instead of full re-index.
- Deploy the frontend to Vercel and the API to a container host.

## Author

Aaron Adler · [github.com/AaronJAdler](https://github.com/AaronJAdler)
