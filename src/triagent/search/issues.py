"""find_duplicates: hybrid search over past issues.

Keyword side: Postgres full-text over title + full body (code and logs included).
Vector side: pgvector over embeddings of the cleaned text. The two rankings are fused with RRF.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import psycopg
from numpy.typing import NDArray
from psycopg import sql
from psycopg.rows import TupleRow

from triagent.models.embedding_lr import Embedder
from triagent.models.labels import clean_text

EMBEDDING_DIM = 384
MAX_SEARCH_CHARS = 20_000  # Postgres caps a tsvector at 1 MB; very long logs are cut
RRF_K = 60
CANDIDATES = 50  # taken from each side before fusion
DEFAULT_SOURCE = "analytics.stg_issues"

Mode = Literal["hybrid", "keyword", "vector"]
Connection = psycopg.Connection[TupleRow]

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS search;
CREATE TABLE IF NOT EXISTS search.issue_index (
    number integer PRIMARY KEY,
    title text NOT NULL,
    url text NOT NULL,
    state text NOT NULL,
    created_at timestamptz NOT NULL,
    content_hash text NOT NULL,
    search_text text NOT NULL,
    embedding vector({EMBEDDING_DIM}) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', title), 'A')
        || setweight(to_tsvector('english', search_text), 'B')
    ) STORED
);
CREATE INDEX IF NOT EXISTS issue_index_tsv ON search.issue_index USING gin (tsv);
CREATE INDEX IF NOT EXISTS issue_index_embedding
    ON search.issue_index USING hnsw (embedding vector_cosine_ops);
"""

SOURCE_SQL = """
SELECT DISTINCT ON (issue_number) issue_number, title, body, state, created_at
FROM {source}
ORDER BY issue_number, updated_at DESC
"""

UPSERT_SQL = """
INSERT INTO search.issue_index
    (number, title, url, state, created_at, content_hash, search_text, embedding)
VALUES (%(number)s, %(title)s, %(url)s, %(state)s, %(created_at)s, %(content_hash)s,
        %(search_text)s, %(embedding)s::vector)
ON CONFLICT (number) DO UPDATE SET
    title = EXCLUDED.title, url = EXCLUDED.url, state = EXCLUDED.state,
    content_hash = EXCLUDED.content_hash, search_text = EXCLUDED.search_text,
    embedding = EXCLUDED.embedding
"""

# Any word of the query may match (OR), ranked by how well the issue covers them.
KEYWORD_SQL = """
WITH q AS (
    SELECT to_tsquery('simple', string_agg(lexeme, ' | ')) AS query
    FROM unnest(to_tsvector('english', %(text)s))
    WHERE lexeme ~ '^[[:alnum:]_]+$'
)
SELECT i.number
FROM search.issue_index AS i, q
WHERE i.tsv @@ q.query AND i.created_at < %(before)s AND i.number <> %(exclude)s
ORDER BY ts_rank_cd(i.tsv, q.query) DESC, i.number
LIMIT %(limit)s
"""

VECTOR_SQL = """
SELECT number
FROM search.issue_index
WHERE created_at < %(before)s AND number <> %(exclude)s
ORDER BY embedding <=> %(embedding)s::vector
LIMIT %(limit)s
"""


@dataclass(frozen=True)
class SourceIssue:
    number: int
    title: str
    body: str | None
    state: str
    created_at: datetime


@dataclass(frozen=True)
class Match:
    number: int
    title: str
    url: str
    state: str
    score: float


def content_hash(title: str, body: str | None) -> str:
    text = f"{title}\n{body or ''}"
    return hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()


def search_text(title: str, body: str | None) -> str:
    return f"{title}\n{body or ''}"[:MAX_SEARCH_CHARS]


def to_pgvector(vector: NDArray[np.floating] | Sequence[float]) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vector) + "]"


def issue_url(repo: str, number: int) -> str:
    return f"https://github.com/{repo}/issues/{number}"


def rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank); highest total first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, number in enumerate(ranking, start=1):
            scores[number] = scores.get(number, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def ensure_schema(conn: Connection) -> None:
    conn.execute(SCHEMA_SQL)


def refresh(
    conn: Connection,
    embedder: Embedder,
    repo: str,
    source: str = DEFAULT_SOURCE,
    batch_size: int = 256,
) -> tuple[int, int]:
    """Embed new and changed issues, update the state of all. Returns (embedded, total)."""
    query = sql.SQL(SOURCE_SQL).format(source=sql.Identifier(*source.split(".")))
    issues = [SourceIssue(*row) for row in conn.execute(query)]
    known: dict[int, str] = {
        row[0]: row[1]
        for row in conn.execute("SELECT number, content_hash FROM search.issue_index")
    }
    changed = [i for i in issues if known.get(i.number) != content_hash(i.title, i.body)]

    for start in range(0, len(changed), batch_size):
        batch = changed[start : start + batch_size]
        vectors = embedder.embed([clean_text(i.title, i.body) for i in batch])
        rows = [
            {
                "number": i.number,
                "title": i.title,
                "url": issue_url(repo, i.number),
                "state": i.state,
                "created_at": i.created_at,
                "content_hash": content_hash(i.title, i.body),
                "search_text": search_text(i.title, i.body),
                "embedding": to_pgvector(vector),
            }
            for i, vector in zip(batch, vectors, strict=True)
        ]
        with conn.cursor() as cur:
            cur.executemany(UPSERT_SQL, rows)

    with conn.cursor() as cur:
        cur.executemany(
            "UPDATE search.issue_index SET state = %s WHERE number = %s AND state <> %s",
            [(i.state, i.number, i.state) for i in issues],
        )
    return len(changed), len(issues)


def find_duplicates(
    conn: Connection,
    embedder: Embedder,
    title: str,
    body: str | None,
    k: int = 5,
    before: datetime | None = None,
    exclude: int | None = None,
    mode: Mode = "hybrid",
) -> list[Match]:
    """Top-k past issues most similar to this one. Only issues created before `before`."""
    params = {
        "before": before or datetime.now(UTC),
        "exclude": exclude if exclude is not None else -1,
        "limit": CANDIDATES,
    }
    rankings: list[list[int]] = []
    if mode in ("hybrid", "keyword"):
        text = search_text(title, body)
        rankings.append([r[0] for r in conn.execute(KEYWORD_SQL, {**params, "text": text})])
    if mode in ("hybrid", "vector"):
        vector = embedder.embed([clean_text(title, body)])[0]
        conn.execute("SET hnsw.ef_search = 200")  # default 40 would cap results below 50
        embedding = to_pgvector(vector)
        rankings.append(
            [r[0] for r in conn.execute(VECTOR_SQL, {**params, "embedding": embedding})]
        )

    fused = rrf(rankings)[:k]
    numbers = [number for number, _ in fused]
    details = {
        row[0]: row
        for row in conn.execute(
            "SELECT number, title, url, state FROM search.issue_index WHERE number = ANY(%s)",
            (numbers,),
        )
    }
    return [
        Match(number, details[number][1], details[number][2], details[number][3], round(score, 5))
        for number, score in fused
    ]
