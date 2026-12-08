"""Tests for target labels, text cleaning and the time-based split."""

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from triagent.data.github_client import RawIssue
from triagent.models.labels import (
    KIND_OTHER,
    SIG_OTHER,
    TARGET_LABELS,
    Example,
    clean_text,
    is_settled,
    load_jsonl,
    prepare,
    target_labels,
    time_split,
)

START = datetime(2026, 1, 1, tzinfo=UTC)


def make_issue(number: int, labels: list[str], state: str = "closed", **extra: Any) -> RawIssue:
    created = START + timedelta(days=number)
    data = {
        "number": number,
        "title": f"Issue {number}",
        "body": "Pod keeps restarting",
        "state": state,
        "labels": labels,
        "comments": 0,
        "created_at": created,
        "updated_at": created,
        **extra,
    }
    return RawIssue.model_validate(data)


def test_target_labels_maps_rare_labels_and_ignores_others() -> None:
    raw = ["kind/regression", "kind/support", "sig/node", "sig/windows", "needs-triage"]
    assert target_labels(raw) == ("kind/bug", "kind/other", "sig/node", SIG_OTHER)


def test_every_target_label_is_in_the_label_list() -> None:
    raw = ["kind/bug", "kind/documentation", "sig/storage", "sig/release"]
    assert set(target_labels(raw)) <= set(TARGET_LABELS)


def test_is_settled() -> None:
    assert is_settled(make_issue(1, ["sig/node"], state="closed"))
    assert is_settled(make_issue(2, ["sig/node", "triage/accepted"], state="open"))
    assert not is_settled(make_issue(3, ["sig/node", "needs-triage"], state="open"))


def test_clean_text_removes_code_blocks_and_template_comments() -> None:
    body = "<!-- Please fill in -->\nIt fails:\n```\nTraceback ...\n```\n\n  Help?"
    assert clean_text("Crash", body) == "Crash. It fails: Help?"
    assert clean_text("Crash", None) == "Crash."


def test_prepare_keeps_settled_labelled_issues_once() -> None:
    issues = [
        make_issue(1, ["kind/bug", "sig/node"]),
        make_issue(2, ["needs-triage"]),  # no target labels
        make_issue(3, ["sig/node"], state="open"),  # not settled
        make_issue(1, ["kind/bug", "sig/storage"]),  # newer snapshot of issue 1 wins
    ]
    examples = prepare(issues)

    assert [e.number for e in examples] == [1]
    assert examples[0].labels == ("kind/bug", "sig/storage")


def test_time_split_is_ordered_and_does_not_leak() -> None:
    examples = [
        Example(n, "text", ("sig/node",), START + timedelta(days=n)) for n in range(100, 0, -1)
    ]
    split = time_split(examples)

    assert (len(split.train), len(split.val), len(split.test)) == (80, 10, 10)
    assert max(e.created_at for e in split.train) < min(e.created_at for e in split.val)
    assert max(e.created_at for e in split.val) < min(e.created_at for e in split.test)


def test_load_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "issues.jsonl"
    path.write_text(make_issue(1, ["sig/node"]).model_dump_json() + "\n\n")

    assert [issue.number for issue in load_jsonl(path)] == [1]


def test_dbt_label_mapping_matches_target_labels() -> None:
    seed = Path(__file__).parents[2] / "dbt" / "seeds" / "label_mapping.csv"
    with seed.open() as file:
        targets = {row["target_label"] for row in csv.DictReader(file)}

    assert targets | {KIND_OTHER, SIG_OTHER} == set(TARGET_LABELS)
