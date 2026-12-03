"""Settings, loaded from environment variables or a .env file."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ../.env covers running from backend/ with the .env kept at the repo root.
    model_config = SettingsConfigDict(env_file=("../.env", ".env"), extra="ignore")

    # Whose repositories the assistant knows about.
    github_user: str = "AaronJAdler"
    github_token: str | None = None
    include_private: bool = False
    github_api_url: str = "https://api.github.com"

    # Model
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5-5"
    max_output_tokens: int = 2048

    # Data layer
    database_url: str = "postgresql://postgres:postgres@localhost:5432/repo_assistant"
    redis_url: str | None = None
    github_cache_ttl_seconds: int = 300

    # Knowledge (RAG)
    embedding_provider: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_k: int = 6
    chunk_chars: int = 1200
    max_files_per_repo: int = 200
    max_file_bytes: int = 100_000

    # API
    cors_origins: str = "http://localhost:3000"
    host: str = "0.0.0.0"
    port: int = 8000

    # Observability (optional)
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
