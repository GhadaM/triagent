"""Ask Triagent a question; the LLM decides which MCP tools to call.

Usage: uv run python scripts/ask_triagent.py "Is issue #142470 a duplicate?"
"""

import sys

from triagent.agent.mcp_agent import ask


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Is issue #142470 a duplicate? Which labels fit?"
    answer = ask(question)
    for name, arguments in answer.tool_calls:
        print(f"-> {name}({arguments})")
    print(f"\n{answer.text}")


if __name__ == "__main__":
    main()
