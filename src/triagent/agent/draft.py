"""draft_comment: an LLM-written first reply, with a guard that removes links not in the input."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from triagent.agent.llm import Chat, Completion
from triagent.agent.prompts import DRAFT_SYSTEM_PROMPT
from triagent.models.baseline import LabelScore
from triagent.models.labels import clean_text
from triagent.search.issues import Match

MAX_BODY_CHARS = 3_000
_MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")
_BARE_URL = re.compile(r"https?://[^\s<>()\[\]]+")
_TRAILING = ".,;:!?"


@dataclass(frozen=True)
class DocLink:
    title: str
    url: str


@dataclass(frozen=True)
class Draft:
    text: str
    removed_links: list[str]
    completion: Completion


def prow_commands(labels: Sequence[LabelScore]) -> list[str]:
    """'kind/bug' -> '/kind bug'. Our 'other' buckets are not real labels, so they are skipped."""
    commands = []
    for score in labels:
        prefix, _, name = score.label.partition("/")
        if name != "other":
            commands.append(f"/{prefix} {name}")
    return commands


def guard_links(text: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Remove every link that was not in the input. Returns the clean text and what was removed."""
    removed: list[str] = []

    def check_markdown(match: re.Match[str]) -> str:
        url = match.group(2)
        if url in allowed:
            return match.group(0)
        removed.append(url)
        return match.group(1)  # keep the link text, drop the link

    def check_bare(match: re.Match[str]) -> str:
        url = match.group(0).rstrip(_TRAILING)
        if url in allowed:
            return match.group(0)
        removed.append(url)
        return match.group(0)[len(url) :]  # keep trailing punctuation

    text = _MARKDOWN_LINK.sub(check_markdown, text)
    return _BARE_URL.sub(check_bare, text), removed


def build_user_message(
    number: int | None,
    title: str,
    body: str | None,
    labels: Sequence[LabelScore],
    duplicates: Sequence[Match],
    docs: Sequence[DocLink],
) -> str:
    header = f"Issue #{number}: {title}" if number else f"New issue: {title}"
    lines = [header, "", "Issue text:", clean_text(title, body)[:MAX_BODY_CHARS], ""]
    lines += ["Suggested labels (classifier probability):"]
    lines += [f"- {s.label} ({s.probability:.2f})" for s in labels] or ["- none"]
    lines += ["", "Possible duplicates (most similar first):"]
    lines += [f"- #{m.number} [{m.state}] {m.title}: {m.url}" for m in duplicates] or ["- none"]
    lines += ["", "Relevant docs:"]
    lines += [f"- {d.title}: {d.url}" for d in docs] or ["- none"]
    return "\n".join(lines)


def draft_comment(
    chat: Chat,
    number: int | None,
    title: str,
    body: str | None,
    labels: Sequence[LabelScore],
    duplicates: Sequence[Match],
    docs: Sequence[DocLink],
) -> Draft:
    message = build_user_message(number, title, body, labels, duplicates, docs)
    completion = chat.complete(DRAFT_SYSTEM_PROMPT, message)
    allowed = {m.url for m in duplicates} | {d.url for d in docs}
    text, removed = guard_links(completion.text.strip(), allowed)
    commands = prow_commands(labels)
    if commands:
        text = f"{text}\n\n" + "\n".join(commands)
    return Draft(text, removed, completion)
