import httpx
import pytest
from conftest import USER, github_handler

from repo_assistant.config import Settings
from repo_assistant.github_client import GitHubClient, GitHubError


async def test_lists_only_public_repos_without_a_token(github):
    assert {r.name for r in await github.list_repos()} == {"wildfire-feed", "payments-lakehouse"}


async def test_private_repos_need_both_token_and_opt_in():
    transport = httpx.MockTransport(github_handler)
    token_only = GitHubClient(
        Settings(_env_file=None, github_user=USER, github_token="t", include_private=False),
        transport=transport,
    )
    opted_in = GitHubClient(
        Settings(_env_file=None, github_user=USER, github_token="t", include_private=True),
        transport=transport,
    )
    assert "secret-plans" not in {r.name for r in await token_only.list_repos()}
    assert "secret-plans" in {r.name for r in await opted_in.list_repos()}
    # The token could read the private file, but the allow-list refuses it.
    with pytest.raises(GitHubError, match="not one of"):
        await token_only.read_file("secret-plans", "README.md")
    assert "swordfish" in await opted_in.read_file("secret-plans", "README.md")
    await token_only.aclose()
    await opted_in.aclose()


async def test_read_file_and_guards(github):
    assert "risk_score" in await github.read_file("wildfire-feed", "src/risk.py")
    assert "risk_score" in await github.read_file("WILDFIRE-FEED", "/src/risk.py")
    with pytest.raises(GitHubError, match="Invalid file path"):
        await github.read_file("wildfire-feed", "../other/README.md")
    with pytest.raises(GitHubError, match="Not found"):
        await github.read_file("wildfire-feed", "nope.md")
    with pytest.raises(GitHubError, match="not one of"):
        await github.read_file("someone-elses-repo", "README.md")


async def test_download_skips_non_files_and_big_files(github):
    repo = await github.get_repo("wildfire-feed")
    files = dict(await github.download_files(repo, max_file_bytes=40))
    assert "node_modules/junk/index.js" in files  # filtering by type happens at ingest
    assert "README.md" not in files  # over the 40-byte cap


async def test_commits_and_issues(github):
    commits = await github.list_commits("wildfire-feed")
    assert commits == [
        {
            "sha": "0123456",
            "date": "2026-01-02T03:04:05Z",
            "author": "Octo",
            "message": "Add risk scoring",
        }
    ]
    issues = await github.list_issues("wildfire-feed", state="bogus")
    assert issues[0]["number"] == 7 and issues[0]["kind"] == "issue"


async def test_json_responses_are_cached(settings):
    calls = []

    def counting(request):
        calls.append(request.url.path)
        return github_handler(request)

    client = GitHubClient(settings, transport=httpx.MockTransport(counting))
    await client.list_commits("wildfire-feed")
    await client.list_commits("wildfire-feed")
    assert calls.count(f"/users/{USER}/repos") == 1
    assert calls.count(f"/repos/{USER}/wildfire-feed/commits") == 1
    await client.aclose()


async def test_rate_limit_has_a_helpful_message(settings):
    def limited(request):
        return httpx.Response(403, headers={"x-ratelimit-remaining": "0"}, json={})

    client = GitHubClient(settings, transport=httpx.MockTransport(limited))
    with pytest.raises(GitHubError, match="rate limit"):
        await client.list_repos()
    await client.aclose()
