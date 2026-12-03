"""Read-only GitHub REST client, scoped to one user's repositories.

JSON responses are cached (Redis when configured, otherwise in-process) so the
agent can call tools freely without burning the API rate limit.
"""

import base64
import io
import json
import tarfile
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .config import Settings

MAX_TARBALL_BYTES = 100 * 1024 * 1024


class GitHubError(Exception):
    pass


@dataclass(frozen=True)
class RepoInfo:
    name: str
    description: str
    language: str
    default_branch: str
    private: bool
    html_url: str
    updated_at: str
    archived: bool = False
    fork: bool = False


class Cache(Protocol):
    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, ttl: int) -> None: ...


class MemoryCache:
    def __init__(self) -> None:
        self._data: dict[str, tuple[float, str]] = {}

    async def get(self, key: str) -> str | None:
        entry = self._data.get(key)
        if entry is None or entry[0] < time.monotonic():
            self._data.pop(key, None)
            return None
        return entry[1]

    async def set(self, key: str, value: str, ttl: int) -> None:
        self._data[key] = (time.monotonic() + ttl, value)


class RedisCache:
    def __init__(self, url: str) -> None:
        import redis.asyncio as redis

        self._redis = redis.from_url(url, decode_responses=True)

    async def get(self, key: str) -> str | None:
        return await self._redis.get(key)

    async def set(self, key: str, value: str, ttl: int) -> None:
        await self._redis.set(key, value, ex=ttl)

    async def aclose(self) -> None:
        await self._redis.aclose()


def build_cache(settings: Settings) -> Cache:
    return RedisCache(settings.redis_url) if settings.redis_url else MemoryCache()


class GitHubClient:
    def __init__(
        self,
        settings: Settings,
        cache: Cache | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._user = settings.github_user
        self._include_private = settings.include_private and bool(settings.github_token)
        self._ttl = settings.github_cache_ttl_seconds
        self._cache = cache or MemoryCache()
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "repo-assistant",
        }
        if settings.github_token:
            headers["Authorization"] = f"Bearer {settings.github_token}"
        self._http = httpx.AsyncClient(
            base_url=settings.github_api_url,
            headers=headers,
            timeout=30,
            follow_redirects=True,
            transport=transport,
        )

    @property
    def user(self) -> str:
        return self._user

    async def aclose(self) -> None:
        await self._http.aclose()
        close = getattr(self._cache, "aclose", None)
        if close:
            await close()

    async def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        key = f"gh:{self._user}:{int(self._include_private)}:{path}:" + json.dumps(
            params or {}, sort_keys=True
        )
        cached = await self._cache.get(key)
        if cached is not None:
            return json.loads(cached)
        response = await self._http.get(path, params=params)
        self._raise_for_status(response, path)
        await self._cache.set(key, response.text, self._ttl)
        return response.json()

    @staticmethod
    def _raise_for_status(response: httpx.Response, path: str) -> None:
        if response.is_success:
            return
        if (
            response.status_code in (403, 429)
            and response.headers.get("x-ratelimit-remaining") == "0"
        ):
            raise GitHubError(
                "GitHub API rate limit reached. Set GITHUB_TOKEN to raise the limit, "
                "or wait for it to reset."
            )
        if response.status_code == 404:
            raise GitHubError(f"Not found on GitHub: {path}")
        raise GitHubError(f"GitHub returned HTTP {response.status_code} for {path}")

    async def list_repos(self) -> list[RepoInfo]:
        """Repositories owned by the configured user that the assistant may see."""
        repos: list[RepoInfo] = []
        page = 1
        while True:
            if self._include_private:
                path = "/user/repos"
                params = {"affiliation": "owner", "per_page": 100, "page": page, "sort": "updated"}
            else:
                path = f"/users/{self._user}/repos"
                params = {"type": "owner", "per_page": 100, "page": page, "sort": "updated"}
            batch = await self._get_json(path, params)
            for item in batch:
                if item["owner"]["login"].lower() != self._user.lower():
                    continue
                if item.get("private") and not self._include_private:
                    continue
                repos.append(
                    RepoInfo(
                        name=item["name"],
                        description=item.get("description") or "",
                        language=item.get("language") or "",
                        default_branch=item.get("default_branch") or "main",
                        private=bool(item.get("private")),
                        html_url=item["html_url"],
                        updated_at=item.get("updated_at") or "",
                        archived=bool(item.get("archived")),
                        fork=bool(item.get("fork")),
                    )
                )
            if len(batch) < 100:
                return repos
            page += 1

    async def get_repo(self, name: str) -> RepoInfo:
        """Resolve a repo by name, refusing anything outside the allowed set."""
        for repo in await self.list_repos():
            if repo.name.lower() == name.strip().lower():
                return repo
        raise GitHubError(
            f"'{name}' is not one of {self._user}'s repositories that this assistant can access."
        )

    async def download_files(
        self, repo: RepoInfo, *, max_file_bytes: int
    ) -> list[tuple[str, bytes]]:
        """Fetch every regular file in the default branch with one tarball request.

        The archive is read in memory and never extracted to disk.
        """
        url = f"/repos/{self._user}/{repo.name}/tarball/{repo.default_branch}"
        buffer = io.BytesIO()
        async with self._http.stream("GET", url) as response:
            if response.status_code == 404:
                return []  # empty repository
            self._raise_for_status(response, url)
            async for part in response.aiter_bytes():
                buffer.write(part)
                if buffer.tell() > MAX_TARBALL_BYTES:
                    raise GitHubError(f"{repo.name} is too large to ingest")
        buffer.seek(0)

        files: list[tuple[str, bytes]] = []
        with tarfile.open(fileobj=buffer, mode="r:gz") as archive:
            for member in archive:
                if not member.isfile() or member.size > max_file_bytes:
                    continue
                # Entries look like "<user>-<repo>-<sha>/path/in/repo".
                _, _, path = member.name.partition("/")
                if not path:
                    continue
                handle = archive.extractfile(member)
                if handle is not None:
                    files.append((path, handle.read()))
        return files

    async def read_file(self, repo_name: str, path: str) -> str:
        repo = await self.get_repo(repo_name)
        clean = path.strip().lstrip("/")
        if not clean or ".." in clean.split("/"):
            raise GitHubError("Invalid file path")
        data = await self._get_json(f"/repos/{self._user}/{repo.name}/contents/{clean}")
        if isinstance(data, list):
            names = ", ".join(sorted(entry["name"] for entry in data))
            return f"{clean} is a directory containing: {names}"
        if data.get("encoding") != "base64":
            raise GitHubError(f"{clean} is too large or not a regular file")
        return base64.b64decode(data["content"]).decode("utf-8", errors="replace")

    async def list_commits(self, repo_name: str, limit: int = 10) -> list[dict[str, str]]:
        repo = await self.get_repo(repo_name)
        data = await self._get_json(
            f"/repos/{self._user}/{repo.name}/commits", {"per_page": max(1, min(limit, 30))}
        )
        return [
            {
                "sha": item["sha"][:7],
                "date": (item["commit"]["author"] or {}).get("date", ""),
                "author": (item["commit"]["author"] or {}).get("name", ""),
                "message": item["commit"]["message"].split("\n", 1)[0],
            }
            for item in data
        ]

    async def list_issues(self, repo_name: str, state: str = "open") -> list[dict[str, Any]]:
        repo = await self.get_repo(repo_name)
        if state not in ("open", "closed", "all"):
            state = "open"
        data = await self._get_json(
            f"/repos/{self._user}/{repo.name}/issues", {"state": state, "per_page": 30}
        )
        return [
            {
                "number": item["number"],
                "title": item["title"],
                "state": item["state"],
                "kind": "pull request" if "pull_request" in item else "issue",
                "url": item["html_url"],
            }
            for item in data
        ]
