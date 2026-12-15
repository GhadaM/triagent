"""An LLM agent that answers questions with Triagent's MCP tools: model decides which to call."""

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent, Tool

from triagent.agent.llm import flush_traces, groq_client
from triagent.agent.prompts import AGENT_SYSTEM_PROMPT
from triagent.config import get_settings

MAX_STEPS = 6
CallTool = Callable[[str, dict[str, Any]], Awaitable[str]]


@dataclass
class AgentAnswer:
    text: str
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


def to_openai_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    """MCP tool descriptions in the format OpenAI-compatible chat APIs expect."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }
        for tool in tools
    ]


async def agent_loop(
    client: Any, model: str, tools: list[dict[str, Any]], call_tool: CallTool, question: str
) -> AgentAnswer:
    """Ask, run the tools the model picks, feed results back, until it answers."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    answer = AgentAnswer("")
    for _ in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=model, messages=messages, tools=tools, temperature=0.2, reasoning_effort="low"
        )
        message = response.choices[0].message
        if not message.tool_calls:
            answer.text = message.content or ""
            return answer
        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in message.tool_calls
                ],
            }
        )
        for call in message.tool_calls:
            arguments = json.loads(call.function.arguments or "{}")
            answer.tool_calls.append((call.function.name, arguments))
            result = await call_tool(call.function.name, arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    answer.text = "Stopped: too many tool calls."
    return answer


async def ask_async(question: str) -> AgentAnswer:
    settings = get_settings()
    client = groq_client(settings, timeout=60)
    if client is None:
        raise RuntimeError("Set TRIAGENT_GROQ_API_KEY to use the agent")
    server = StdioServerParameters(command=sys.executable, args=["-m", "triagent.mcp_server"])
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = to_openai_tools((await session.list_tools()).tools)

        async def call_tool(name: str, arguments: dict[str, Any]) -> str:
            result = await session.call_tool(name, arguments)
            text = "\n".join(c.text for c in result.content if isinstance(c, TextContent))
            return f"Error: {text}" if result.is_error else text

        return await agent_loop(client, settings.groq_model, tools, call_tool, question)


def ask(question: str) -> AgentAnswer:
    try:
        return asyncio.run(ask_async(question))
    finally:
        flush_traces()
