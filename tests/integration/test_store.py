"""IssueStore against a real Postgres. Skipped unless TRIAGENT_TEST_DATABASE_URL is set."""

import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from triagent.data.github_client import RawIssue
from triagent.data.store import IssueStore

pytestmark = pytest.mark.integration

DATABASE_URL = os.environ.get("TRIAGENT_TEST_DATABASE_URL")
START = datetime(2026, 1, 1, tzinfo=UTC)


def make_issue(number: int, updated_days: int = 0) -> RawIssue:
    updated = START + timedelta(days=updated_days)
    return RawIssue(
        number=number,
        title=f"Issue {number}",
        state="open",
        labels=["sig/node"],
        comments=0,
        created_at=START,
        updated_at=updated,
    )


@pytest.fixture
def store() -> Iterator[IssueStore]:
    if not DATABASE_URL:
        pytest.skip("TRIAGENT_TEST_DATABASE_URL is not set")
    store = IssueStore(DATABASE_URL)
    store.ensure_schema()
    yield store


@pytest.fixture
def repo() -> Iterator[str]:
    """A unique repo name per test, deleted afterwards, so tests never touch real data."""
    name = f"test/{uuid.uuid4().hex[:8]}"
    yield name
    if DATABASE_URL:
        with psycopg.connect(DATABASE_URL) as conn:
            conn.execute("DELETE FROM raw.issues WHERE repo = %s", (name,))


def test_ensure_schema_is_idempotent(store: IssueStore) -> None:
    store.ensure_schema()  # a second run must not fail


def test_insert_is_idempotent(store: IssueStore, repo: str) -> None:
    issues = [make_issue(1), make_issue(2)]

    assert store.insert_snapshots(repo, issues) == 2
    assert store.insert_snapshots(repo, issues) == 0
    assert store.count_snapshots(repo) == 2


def test_an_updated_issue_becomes_a_new_snapshot(store: IssueStore, repo: str) -> None:
    store.insert_snapshots(repo, [make_issue(1, updated_days=0)])
    store.insert_snapshots(repo, [make_issue(1, updated_days=3)])

    assert store.count_snapshots(repo) == 2
    assert store.latest_updated_at(repo) == START + timedelta(days=3)


def test_latest_updated_at_is_none_for_an_empty_repo(store: IssueStore, repo: str) -> None:
    assert store.latest_updated_at(repo) is None
