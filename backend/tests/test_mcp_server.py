from conftest import USER
from mcp import Client

from repo_assistant.mcp_server import build_server


async def test_mcp_server_exposes_the_same_tools(toolkit):
    async with Client(build_server(toolkit, USER)) as client:
        listed = await client.list_tools()
        tools = {t.name: t for t in listed.tools}
        assert set(tools) == {m.__name__ for m in toolkit.methods()}
        assert set(tools["read_file"].input_schema["required"]) == {"repo", "path"}

        result = await client.call_tool("list_repositories", {})
        text = result.content[0].text
        assert "wildfire-feed" in text and "secret-plans" not in text

        search = await client.call_tool(
            "search_code_and_docs", {"query": "medallion architecture on Databricks"}
        )
        assert "payments-lakehouse/README.md" in search.content[0].text

        denied = await client.call_tool("read_file", {"repo": "secret-plans", "path": "README.md"})
        assert denied.content[0].text.startswith("Error:")
