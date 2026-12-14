"""Prefect flows that load GitHub issues into raw.issues in Postgres."""

import argparse
import os
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

import psycopg
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from triagent.config import get_settings
from triagent.data.github_client import GitHubClient, RateLimitError, RawIssue
from triagent.data.store import IssueStore
from triagent.models.embedding_lr import FastEmbedder
from triagent.models.labels import load_jsonl
from triagent.search.issues import ensure_schema, refresh

MAX_RATE_LIMIT_WAIT = 15 * 60  # seconds worth waiting for GitHub's rate limit to reset


@task(retries=3, retry_delay_seconds=[10, 60, 300])
def fetch_issues(since: datetime | None, backfill_days: int) -> list[RawIssue]:
    """Issues updated since the last run; the first run backfills `backfill_days` of history."""
    settings = get_settings()  # secrets are read here, never passed as task parameters
    token = settings.github_token.get_secret_value() if settings.github_token else None
    with GitHubClient(settings.github_repo, token) as client:
        try:
            if since is None:
                created_after = datetime.now(UTC) - timedelta(days=backfill_days)
                return list(client.iter_issues(created_after=created_after))
            return list(client.iter_updated_since(since))
        except RateLimitError as error:
            wait = error.reset_at - time.time()
            if 0 < wait <= MAX_RATE_LIMIT_WAIT:
                get_run_logger().warning("Rate limited; waiting %.0f s before retrying", wait)
                time.sleep(wait + 5)
            raise  # Prefect retries the task


@task(cache_policy=NO_CACHE)
def load_issues(issues: list[RawIssue]) -> int:
    """Store issues as snapshots. Returns how many were new."""
    settings = get_settings()
    return IssueStore(settings.database_url).insert_snapshots(settings.github_repo, issues)


@task(cache_policy=NO_CACHE)
def run_dbt() -> None:
    """Build and test the dbt models. A failing data test fails the flow."""
    settings = get_settings()
    url = urlparse(settings.database_url)
    env = {
        **os.environ,
        "DBT_HOST": url.hostname or "localhost",
        "DBT_PORT": str(url.port or 5432),
        "DBT_USER": url.username or "",
        "DBT_PASSWORD": url.password or "",
        "DBT_DBNAME": url.path.lstrip("/"),
    }
    project = str(settings.dbt_project_dir)
    result = subprocess.run(
        ["dbt", "build", "--project-dir", project, "--profiles-dir", project],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    logger = get_run_logger()
    logger.info(result.stdout[-5000:])
    if result.returncode != 0:
        raise RuntimeError(f"dbt build failed:\n{result.stdout[-5000:]}\n{result.stderr[-2000:]}")


@task(retries=1, retry_delay_seconds=30)
def refresh_issue_index() -> str:
    """Embed new and changed issues into search.issue_index for find_duplicates."""
    settings = get_settings()
    conninfo = settings.database_url  # same as IssueStore: add .get_secret_value() if SecretStr
    with psycopg.connect(conninfo) as conn:
        ensure_schema(conn)
        embedded, total = refresh(conn, FastEmbedder(), settings.github_repo)
    message = f"Issue index: {embedded} embedded, {total} issues in total"
    get_run_logger().info(message)
    return message


@flow(name="ingest-issues")
def ingest_issues(backfill_days: int = 1095) -> int:
    """Incremental ingestion: fetch what changed on GitHub since the last run."""
    logger = get_run_logger()
    settings = get_settings()
    store = IssueStore(settings.database_url)
    store.ensure_schema()

    since = store.latest_updated_at(settings.github_repo)
    logger.info("Fetching %s issues updated since %s", settings.github_repo, since or "the start")
    issues = fetch_issues(since, backfill_days)
    inserted = load_issues(issues)
    total = store.count_snapshots(settings.github_repo)
    logger.info(
        "Fetched %d issues, stored %d new snapshots, %d in total", len(issues), inserted, total
    )
    run_dbt()
    refresh_issue_index()
    return inserted


@flow(name="load-issues-file")
def load_issues_file(path: str = "data/raw/issues_3y.jsonl") -> int:
    """One-off backfill from a JSONL file, so three years don't have to be re-fetched."""
    logger = get_run_logger()
    store = IssueStore(get_settings().database_url)
    store.ensure_schema()
    inserted = load_issues(load_jsonl(Path(path)))
    logger.info("Loaded %s: %d new snapshots", path, inserted)
    run_dbt()
    refresh_issue_index()
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Load GitHub issues into Postgres.")
    parser.add_argument("--from-file", help="Load a JSONL file instead of calling GitHub")
    parser.add_argument("--backfill-days", type=int, default=1095)
    args = parser.parse_args()
    if args.from_file:
        load_issues_file(args.from_file)
    else:
        ingest_issues(args.backfill_days)


if __name__ == "__main__":
    main()
