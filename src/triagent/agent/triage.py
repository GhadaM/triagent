"""Triage in a fixed order: classify -> find duplicates -> search docs -> draft a comment.

A failing tool never sinks the whole triage: its result is empty and a warning says why.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TypeVar

from triagent.agent.draft import DocLink, Draft, draft_comment
from triagent.agent.llm import Chat, Completion
from triagent.models.baseline import LabelScore
from triagent.search.issues import Match

T = TypeVar("T")


@dataclass(frozen=True)
class IssueInput:
    title: str
    body: str | None
    number: int | None = None
    created_at: datetime | None = None


@dataclass(frozen=True)
class Step:
    tool: str
    ms: float
    ok: bool


@dataclass
class TriageResult:
    labels: list[LabelScore] = field(default_factory=list)
    duplicates: list[Match] = field(default_factory=list)
    docs: list[DocLink] = field(default_factory=list)
    draft: str | None = None
    removed_links: list[str] = field(default_factory=list)
    completion: Completion | None = None
    llm_error: bool = False
    steps: list[Step] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def run(self, tool: str, action: Callable[[], T], fallback: T) -> T:
        start = time.perf_counter()
        try:
            value, ok = action(), True
        except Exception as error:
            value, ok = fallback, False
            self.warnings.append(f"{tool} failed: {type(error).__name__}")
        self.steps.append(Step(tool, round((time.perf_counter() - start) * 1000, 1), ok))
        return value


def run_triage(
    issue: IssueInput,
    classify: Callable[[str, str | None], list[LabelScore]],
    find_duplicates: Callable[[IssueInput], list[Match]],
    search_docs: Callable[[IssueInput], list[DocLink]] | None,
    chat: Chat | None,
) -> TriageResult:
    result = TriageResult()
    result.labels = result.run("classify", lambda: classify(issue.title, issue.body), [])
    result.duplicates = result.run("find_duplicates", lambda: find_duplicates(issue), [])
    if search_docs is not None:
        docs_tool = search_docs
        result.docs = result.run("search_docs", lambda: docs_tool(issue), [])
    if chat is None:
        result.warnings.append("No LLM configured: draft skipped")
        return result

    llm = chat
    fallback: Draft | None = None
    draft = result.run(
        "draft_comment",
        lambda: draft_comment(
            llm,
            issue.number,
            issue.title,
            issue.body,
            result.labels,
            result.duplicates,
            result.docs,
        ),
        fallback,
    )
    if draft is None:
        result.llm_error = True
    else:
        result.draft, result.removed_links = draft.text, draft.removed_links
        result.completion = draft.completion
    return result
