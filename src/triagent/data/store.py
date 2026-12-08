"""Postgres storage for raw issue snapshots: the L in ELT."""

from collections.abc import Iterable
from datetime import datetime

import psycopg
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from triagent.data.github_client import RawIssue

SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS raw;
CREATE TABLE IF NOT EXISTS raw.issues (
    id BIGSERIAL PRIMARY KEY,
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    payload JSONB NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (repo, number, updated_at)
);
CREATE INDEX IF NOT EXISTS issues_repo_updated_idx ON raw.issues (repo, updated_at);
"""


class IssueStore:
    """Append-only snapshots: every change to an issue is kept as a new row."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def _connect(self) -> psycopg.Connection[TupleRow]:
        return psycopg.connect(self.database_url)

    def ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(SCHEMA_SQL)

    def insert_snapshots(self, repo: str, issues: Iterable[RawIssue]) -> int:
        """Store issues as snapshots; an identical snapshot is skipped. Returns rows inserted."""
        rows = [
            (repo, issue.number, issue.updated_at, Jsonb(issue.model_dump(mode="json")))
            for issue in issues
        ]
        if not rows:
            return 0
        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO raw.issues (repo, number, updated_at, payload) "
                "VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (repo, number, updated_at) DO NOTHING",
                rows,
            )
            return cur.rowcount

    def latest_updated_at(self, repo: str) -> datetime | None:
        """When the newest stored snapshot was last updated on GitHub (None if empty)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT max(updated_at) FROM raw.issues WHERE repo = %s", (repo,)
            ).fetchone()
        latest: datetime | None = row[0] if row else None
        return latest

    def count_snapshots(self, repo: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT count(*) FROM raw.issues WHERE repo = %s", (repo,)
            ).fetchone()
        count: int = row[0] if row else 0
        return count
