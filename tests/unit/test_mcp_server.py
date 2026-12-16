import asyncio
from typing import Any

import pytest

from triagent import mcp_server
from triagent.config import get_settings


def test_exposes_the_four_tools() -> None:
    tools = asyncio.run(mcp_server.mcp.list_tools())
    assert {t.name for t in tools} == {
        "get_issue",
        "classify_issue",
        "find_duplicates",
        "triage_issue",
        "search_docs",
    }


def test_triage_issue_sends_only_given_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def fake_request(url: str, payload: dict[str, Any] | None = None, timeout: float = 60) -> Any:
        sent["url"], sent["payload"] = url, payload
        return {"ok": True}

    monkeypatch.setattr(mcp_server, "_request", fake_request)
    assert mcp_server.triage_issue(number=142470) == {"ok": True}
    assert sent["url"].endswith("/triage")
    assert sent["payload"] == {"number": 142470}


def test_find_duplicates_by_number_reads_the_issue_first(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, Any]] = []

    def fake_request(url: str, payload: dict[str, Any] | None = None, timeout: float = 60) -> Any:
        calls.append((url, payload))
        if "api.github.com" in url:
            return {
                "title": "GPU test flakes",
                "body": "nvidia-smi",
                "state": "open",
                "labels": [],
                "html_url": "https://github.com/k/k/issues/142470",
            }
        return {"matches": []}

    monkeypatch.setattr(mcp_server, "_request", fake_request)
    mcp_server.find_duplicates(number=142470)
    assert calls[1] == (
        f"{get_settings().api_url}/duplicates",
        {"title": "GPU test flakes", "body": "nvidia-smi", "number": 142470, "k": 5},
    )
