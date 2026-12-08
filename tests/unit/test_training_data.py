"""Tests for turning training-mart rows into examples, without a database."""

from datetime import UTC, datetime

from triagent.data.training_data import rows_to_split


def test_rows_to_split_cleans_text_and_groups_by_split() -> None:
    created = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [
        (1, "Crash", "<!-- template -->boom", ["sig/node", "kind/bug"], created, "train"),
        (2, "Slow", "", ["sig/storage"], created, "test"),
        (3, "Later", "", ["sig/cli"], created, "future"),
    ]

    split = rows_to_split(rows)

    assert [e.number for e in split.train] == [1]
    assert split.train[0].text == "Crash. boom"
    assert split.train[0].labels == ("kind/bug", "sig/node")
    assert split.val == []
    assert [e.number for e in split.test] == [2]
