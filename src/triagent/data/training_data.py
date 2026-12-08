"""Read the training mart built by dbt. Text cleaning stays in Python, shared with the API."""

from collections.abc import Iterable
from typing import Any

import psycopg

from triagent.models.labels import Example, Split, clean_text

QUERY = """
SELECT issue_number, title, body, target_labels, created_at, split
FROM analytics.fct_training_issues
WHERE repo = %s AND split IN ('train', 'val', 'test')
ORDER BY created_at, issue_number
"""


def rows_to_split(rows: Iterable[tuple[Any, ...]]) -> Split:
    """Group mart rows into train, validation and test examples."""
    buckets: dict[str, list[Example]] = {"train": [], "val": [], "test": []}
    for number, title, body, labels, created_at, split in rows:
        if split in buckets:
            buckets[split].append(
                Example(
                    number=number,
                    text=clean_text(title, body),
                    labels=tuple(sorted(labels)),
                    created_at=created_at,
                )
            )
    return Split(train=buckets["train"], val=buckets["val"], test=buckets["test"])


def load_split(database_url: str, repo: str) -> Split:
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(QUERY, (repo,)).fetchall()
    return rows_to_split(rows)
