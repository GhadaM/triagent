"""Prefect flow drift-report: recent issues vs the training data, with Evidently.

Usage: uv run python -m triagent.pipelines.drift
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact
from prefect.cache_policies import NO_CACHE

from triagent.config import get_settings
from triagent.data.snapshot import SNAPSHOT_PATH, load_split_from_parquet
from triagent.models.baseline import BaselineModel
from triagent.monitoring.drift import (
    DRIFT_SCHEMA_SQL,
    DriftSummary,
    build_frame,
    run_report,
    summary_markdown,
)

WINDOW_DAYS = 30
Issues = list[tuple[str, str | None]]

LATEST = """
SELECT DISTINCT ON (issue_number) issue_number, title, body, created_at
FROM analytics.stg_issues
ORDER BY issue_number, updated_at DESC
"""
REFERENCE_SQL = f"SELECT title, body FROM ({LATEST}) AS l WHERE issue_number = ANY(%s)"
CURRENT_SQL = f"SELECT title, body FROM ({LATEST}) AS l WHERE created_at >= %s"


def _database_url() -> str:
    return get_settings().database_url  # add .get_secret_value() if it's a SecretStr


@task(cache_policy=NO_CACHE)
def load_issues(since: datetime) -> tuple[Issues, Issues]:
    """Reference: the held-out test split (newest data the model was validated on, never trained on)
    Current: issues created since `since`."""
    train_numbers = [e.number for e in load_split_from_parquet(SNAPSHOT_PATH).test]
    with psycopg.connect(_database_url()) as conn:
        reference = [(r[0], r[1]) for r in conn.execute(REFERENCE_SQL, (train_numbers,))]
        current = [(r[0], r[1]) for r in conn.execute(CURRENT_SQL, (since,))]
    return reference, current


@task(cache_policy=NO_CACHE)
def compare(reference: Issues, current: Issues, html_path: Path) -> DriftSummary:
    model = BaselineModel.load(get_settings().model_path)
    return run_report(build_frame(reference, model), build_frame(current, model), html_path)


@task(cache_policy=NO_CACHE)
def record(summary: DriftSummary, current_rows: int, reference_rows: int) -> None:
    with psycopg.connect(_database_url()) as conn:
        conn.execute(DRIFT_SCHEMA_SQL)
        conn.execute(
            "INSERT INTO monitoring.drift_runs (window_days, current_rows, reference_rows,"
            " drifted_columns, drift_share, drifted) VALUES (%s, %s, %s, %s, %s, %s)",
            (
                WINDOW_DAYS,
                current_rows,
                reference_rows,
                summary.drifted_columns,
                summary.drift_share,
                summary.drifted,
            ),
        )


@flow(name="drift-report")
def drift_report() -> None:
    logger = get_run_logger()
    now = datetime.now(UTC)
    reference, current = load_issues(now - timedelta(days=WINDOW_DAYS))
    if not current:
        logger.warning("No issues in the last %d days: run the ingest flow first", WINDOW_DAYS)
        return
    html_path = Path("reports/drift") / f"drift_{now:%Y-%m-%d}.html"
    summary = compare(reference, current, html_path)
    record(summary, len(current), len(reference))
    create_markdown_artifact(
        key="drift-report",
        markdown=summary_markdown(summary, len(current), len(reference), WINDOW_DAYS, html_path),
        description="Evidently drift: recent issues vs training data",
    )
    logger.info(
        "Drift: %d columns (%.0f%%): %s",
        summary.drifted_columns,
        summary.drift_share * 100,
        ", ".join(summary.drifted) or "none",
    )


if __name__ == "__main__":
    drift_report()
