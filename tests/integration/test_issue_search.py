import os
import zlib
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime

import numpy as np
import psycopg
import pytest
from numpy.typing import NDArray
from psycopg.rows import TupleRow

from triagent.search.issues import EMBEDDING_DIM, ensure_schema, find_duplicates, refresh

pytestmark = pytest.mark.integration


class HashEmbedder:
    """Bag of hashed words: similar wording gives similar vectors, no model needed."""

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        vectors = np.full((len(texts), EMBEDDING_DIM), 1e-3, dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                vectors[row, zlib.crc32(word.encode()) % EMBEDDING_DIM] += 1
        return vectors


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[TupleRow]]:
    url = os.environ.get("TRIAGENT_TEST_DATABASE_URL")
    if not url:
        pytest.skip("TRIAGENT_TEST_DATABASE_URL is not set")
    with psycopg.connect(url) as connection:
        ensure_schema(connection)
        connection.execute("TRUNCATE search.issue_index")
        connection.execute(
            "CREATE TEMP TABLE src_issues (issue_number int, title text, body text, state text,"
            " created_at timestamptz, updated_at timestamptz)"
        )
        rows = [
            (1, "Kubelet crashes on node restart", "panic in kubelet", "closed", "2025-01-01"),
            (2, "kubectl apply fails with conflict", "server side apply", "open", "2025-02-01"),
            (3, "Scheduler ignores node affinity", "pods land anywhere", "open", "2025-03-01"),
            (4, "Kubelet crashes on node restart", "same panic again", "open", "2026-06-01"),
        ]
        with connection.cursor() as cur:
            cur.executemany(
                "INSERT INTO src_issues VALUES (%s, %s, %s, %s, %s, %s)",
                [(*row, row[4]) for row in rows],
            )
        yield connection
        connection.rollback()


def test_refresh_embeds_only_new_or_changed_issues(conn: psycopg.Connection[TupleRow]) -> None:
    assert refresh(conn, HashEmbedder(), "k/k", source="src_issues") == (4, 4)
    assert refresh(conn, HashEmbedder(), "k/k", source="src_issues") == (0, 4)


@pytest.mark.parametrize("mode", ["hybrid", "keyword", "vector"])
def test_finds_the_older_duplicate_only(conn: psycopg.Connection[TupleRow], mode: str) -> None:
    refresh(conn, HashEmbedder(), "k/k", source="src_issues")
    matches = find_duplicates(
        conn,
        HashEmbedder(),
        "Kubelet crashes after node restart",
        "kubelet panic",
        before=datetime(2026, 1, 1, tzinfo=UTC),
        mode=mode,  # type: ignore[arg-type]
    )
    numbers = [m.number for m in matches]
    assert numbers[0] == 1
    assert 4 not in numbers  # created after the query: must not be visible
