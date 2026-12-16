"""Triagent's tools as an MCP server (stdio). Each tool calls the Triagent HTTP API.

Usage: uv run python -m triagent.mcp_server
"""

import json
import urllib.request
from typing import Any

from mcp.server.mcpserver import MCPServer

from triagent.config import get_settings

mcp = MCPServer("triagent")


def _request(url: str, payload: dict[str, Any] | None = None, timeout: float = 60) -> Any:
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


@mcp.tool()
def get_issue(number: int) -> dict[str, Any]:
    """Read a kubernetes/kubernetes GitHub issue: title, body, state, labels and URL."""
    settings = get_settings()
    data = _request(f"https://api.github.com/repos/{settings.github_repo}/issues/{number}")
    return {
        "number": number,
        "title": data["title"],
        "body": (data.get("body") or "")[:4000],
        "state": data["state"],
        "labels": [label["name"] for label in data.get("labels", [])],
        "url": data["html_url"],
    }


def _issue_text(number: int | None, title: str, body: str) -> tuple[str, str]:
    """Use the given text, or read the issue from GitHub when only a number is given."""
    if title:
        return title, body
    if number is None:
        raise ValueError("Give an issue number, or a title and body")
    issue = get_issue(number)
    return issue["title"], issue["body"]


@mcp.tool()
def classify_issue(number: int | None = None, title: str = "", body: str = "") -> Any:
    """Suggest kind/* (what it is) and sig/* (which team owns it) labels for one issue.
    Give its number, or its title and body."""
    title, body = _issue_text(number, title, body)
    return _request(f"{get_settings().api_url}/classify", {"title": title, "body": body})


@mcp.tool()
def find_duplicates(number: int | None = None, title: str = "", body: str = "", k: int = 5) -> Any:
    """Find past issues similar to one issue (hybrid keyword + semantic search).
    Give its number, or its title and body."""
    title, body = _issue_text(number, title, body)
    payload = {"title": title, "body": body, "number": number, "k": k}
    return _request(f"{get_settings().api_url}/duplicates", payload)


@mcp.tool()
def triage_issue(
    number: int | None = None, title: str | None = None, body: str | None = None
) -> Any:
    """Full triage: labels, possible duplicates and draft first-reply. Give number or title."""
    payload = {k: v for k, v in {"number": number, "title": title, "body": body}.items() if v}
    return _request(f"{get_settings().api_url}/triage", payload)


@mcp.tool()
def search_docs(query: str = "", number: int | None = None, k: int = 5) -> Any:
    """Find Kubernetes documentation sections relevant to a question or to an issue.
    Give a question, or an issue number."""
    if not query:
        title, body = _issue_text(number, "", "")
        query = f"{title}\n{body}"
    return _request(f"{get_settings().api_url}/search_docs", {"query": query[:5000], "k": k})


if __name__ == "__main__":
    mcp.run()
