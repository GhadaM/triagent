"""Turn raw issues into training examples: target labels, clean text and a time-based split.

This is a temporary Python stand-in for the dbt models. The same rules move into SQL later.
"""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from triagent.data.github_client import RawIssue

# The SIGs the model predicts, from the EDA. Every other sig/* label becomes "sig/other".
TOP_SIGS = (
    "sig/node",
    "sig/api-machinery",
    "sig/scheduling",
    "sig/storage",
    "sig/apps",
    "sig/cli",
    "sig/auth",
    "sig/network",
    "sig/testing",
    "sig/scalability",
)
SIG_OTHER = "sig/other"

# Common kinds are kept; rare ones are grouped, and regressions count as bugs.
KIND_MAP = {
    "kind/bug": "kind/bug",
    "kind/regression": "kind/bug",
    "kind/feature": "kind/feature",
    "kind/flake": "kind/flake",
    "kind/failing-test": "kind/failing-test",
    "kind/cleanup": "kind/cleanup",
}
KIND_OTHER = "kind/other"

TARGET_LABELS: tuple[str, ...] = (
    *sorted(set(KIND_MAP.values())),
    KIND_OTHER,
    *TOP_SIGS,
    SIG_OTHER,
)

_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)  # issue-template instructions
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Example:
    """One training example: cleaned text and its target labels."""

    number: int
    text: str
    labels: tuple[str, ...]
    created_at: datetime


@dataclass(frozen=True)
class Split:
    train: list[Example]
    val: list[Example]
    test: list[Example]


def target_labels(raw_labels: Iterable[str]) -> tuple[str, ...]:
    """Map raw GitHub labels to the model's target labels."""
    targets: set[str] = set()
    for label in raw_labels:
        if label.startswith("kind/"):
            targets.add(KIND_MAP.get(label, KIND_OTHER))
        elif label.startswith("sig/"):
            targets.add(label if label in TOP_SIGS else SIG_OTHER)
    return tuple(sorted(targets))


def is_settled(issue: RawIssue) -> bool:
    """Labels are trusted once the issue is closed or a maintainer has accepted it."""
    return issue.state == "closed" or "triage/accepted" in issue.labels


def clean_text(title: str, body: str | None) -> str:
    """Title plus body, without code blocks, template comments or extra whitespace."""
    body = _CODE_BLOCK.sub(" ", body or "")
    body = _HTML_COMMENT.sub(" ", body)
    return _WHITESPACE.sub(" ", f"{title}. {body}").strip()


def prepare(issues: Iterable[RawIssue]) -> list[Example]:
    """Keep settled issues with at least one target label, one example per issue number."""
    examples: dict[int, Example] = {}
    for issue in issues:
        labels = target_labels(issue.labels)
        if not labels or not is_settled(issue):
            continue
        examples[issue.number] = Example(
            number=issue.number,
            text=clean_text(issue.title, issue.body),
            labels=labels,
            created_at=issue.created_at,
        )
    return list(examples.values())


def time_split(examples: Sequence[Example], val_frac: float = 0.1, test_frac: float = 0.1) -> Split:
    """Oldest issues train, newer validate, newest test. Never a random split (no leakage)."""
    ordered = sorted(examples, key=lambda example: (example.created_at, example.number))
    n_test = int(len(ordered) * test_frac)
    n_val = int(len(ordered) * val_frac)
    n_train = len(ordered) - n_val - n_test
    return Split(
        train=ordered[:n_train],
        val=ordered[n_train : n_train + n_val],
        test=ordered[n_train + n_val :],
    )


def load_jsonl(path: Path) -> list[RawIssue]:
    """Read issues saved by scripts/fetch_sample.py."""
    with path.open() as file:
        return [RawIssue.model_validate(json.loads(line)) for line in file if line.strip()]
