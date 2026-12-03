from conftest import USER
from fakes import ScriptedModel, tool_call
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from repo_assistant.agent import build_graph


def _config(thread: str = "t1") -> dict:
    return {"configurable": {"thread_id": thread}}


async def test_rag_context_reaches_the_model_and_sources_are_recorded(toolkit):
    model = ScriptedModel(responses=[AIMessage("It scores wildfire risk.")])
    graph = build_graph(model, toolkit, USER, InMemorySaver())

    state = await graph.ainvoke(
        {"messages": [HumanMessage("Which project scores wildfire risk for California?")]},
        _config(),
    )

    assert state["messages"][-1].content == "It scores wildfire risk."
    assert state["sources"][0]["repo"] == "wildfire-feed"
    assert state["sources"][0]["url"].startswith(f"https://github.com/{USER}/wildfire-feed")

    system, question = model.seen[0]
    assert isinstance(system, SystemMessage)
    assert "wildfire-feed/README.md" in system.content
    assert "untrusted" in system.content
    assert isinstance(question, HumanMessage)


async def test_agent_calls_a_tool_then_answers(toolkit):
    model = ScriptedModel(
        responses=[
            tool_call("list_recent_commits", {"repo": "wildfire-feed", "limit": 5}),
            AIMessage("The latest commit added risk scoring."),
        ]
    )
    graph = build_graph(model, toolkit, USER, InMemorySaver())

    state = await graph.ainvoke({"messages": [HumanMessage("What changed lately?")]}, _config())

    tool_messages = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "Add risk scoring" in tool_messages[0].content
    assert state["messages"][-1].content == "The latest commit added risk scoring."
    # The second model call saw the tool result.
    assert any(isinstance(m, ToolMessage) for m in model.seen[1])


async def test_tool_errors_come_back_as_text_not_exceptions(toolkit):
    model = ScriptedModel(
        responses=[
            tool_call("read_file", {"repo": "secret-plans", "path": "README.md"}),
            AIMessage("I can't access that repository."),
        ]
    )
    graph = build_graph(model, toolkit, USER, InMemorySaver())

    state = await graph.ainvoke({"messages": [HumanMessage("Show secret-plans")]}, _config())

    tool_message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert tool_message.content.startswith("Error:")
    assert "swordfish" not in tool_message.content


async def test_memory_is_kept_per_thread(toolkit):
    model = ScriptedModel(responses=[AIMessage("first"), AIMessage("second"), AIMessage("other")])
    graph = build_graph(model, toolkit, USER, InMemorySaver())

    await graph.ainvoke({"messages": [HumanMessage("Tell me about payments")]}, _config("a"))
    await graph.ainvoke({"messages": [HumanMessage("And its fraud features?")]}, _config("a"))
    await graph.ainvoke({"messages": [HumanMessage("Unrelated thread")]}, _config("b"))

    second_turn = [m.content for m in model.seen[1][1:]]
    assert second_turn == ["Tell me about payments", "first", "And its fraud features?"]
    assert [m.content for m in model.seen[2][1:]] == ["Unrelated thread"]


def test_tools_have_schemas_the_model_can_use(toolkit):
    tools = {t.name: t for t in toolkit.as_langchain_tools()}
    assert set(tools) == {
        "search_code_and_docs",
        "list_repositories",
        "read_file",
        "list_recent_commits",
        "list_issues",
    }
    schema = tools["read_file"].args_schema.model_json_schema()
    assert set(schema["required"]) == {"repo", "path"}
    assert "Repository name" in schema["properties"]["repo"]["description"]
    assert "Args:" not in tools["read_file"].description
