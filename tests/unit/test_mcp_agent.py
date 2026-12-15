import asyncio
import json
from types import SimpleNamespace as Namespace
from typing import Any

from mcp.types import Tool

from triagent.agent.mcp_agent import MAX_STEPS, agent_loop, to_openai_tools


class FakeCompletions:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = replies
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return Namespace(choices=[Namespace(message=self.replies.pop(0))])


def tool_call(name: str, arguments: dict[str, Any]) -> Any:
    return Namespace(id="c1", function=Namespace(name=name, arguments=json.dumps(arguments)))


def fake_client(replies: list[Any]) -> Any:
    return Namespace(chat=Namespace(completions=FakeCompletions(replies)))


async def echo_tool(name: str, arguments: dict[str, Any]) -> str:
    return '{"matches": []}'


def test_model_picks_a_tool_then_answers() -> None:
    client = fake_client(
        [
            Namespace(content=None, tool_calls=[tool_call("find_duplicates", {"title": "x"})]),
            Namespace(content="Likely a duplicate of #1.", tool_calls=None),
        ]
    )
    answer = asyncio.run(agent_loop(client, "m", [], echo_tool, "q"))
    assert answer.text == "Likely a duplicate of #1."
    assert answer.tool_calls == [("find_duplicates", {"title": "x"})]
    second_call = client.chat.completions.calls[1]["messages"]
    assert second_call[-1] == {"role": "tool", "tool_call_id": "c1", "content": '{"matches": []}'}


def test_stops_after_too_many_tool_calls() -> None:
    replies = [
        Namespace(content=None, tool_calls=[tool_call("get_issue", {"number": 1})])
    ] * MAX_STEPS
    answer = asyncio.run(agent_loop(fake_client(list(replies)), "m", [], echo_tool, "q"))
    assert answer.text == "Stopped: too many tool calls."
    assert len(answer.tool_calls) == MAX_STEPS


def test_tools_are_converted_for_the_chat_api() -> None:
    tool = Tool(name="get_issue", description="Read", inputSchema={"type": "object"})
    assert to_openai_tools([tool])[0]["function"] == {
        "name": "get_issue",
        "description": "Read",
        "parameters": {"type": "object"},
    }
