"""Prefect flow index-docs: clone the Kubernetes docs, chunk them, embed them.

Usage: uv run python -m triagent.pipelines.docs
"""

import tempfile
from pathlib import Path

import psycopg
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from triagent.config import get_settings
from triagent.models.embedding_lr import FastEmbedder
from triagent.search.docs import (
    DOCS_DIR,
    DocChunk,
    clone_docs,
    ensure_docs_schema,
    load_chunks,
    rebuild_index,
)


@task(retries=2, retry_delay_seconds=30, cache_policy=NO_CACHE)
def fetch_docs(target: Path) -> str:
    return clone_docs(target)


@task(cache_policy=NO_CACHE)
def chunk_docs(root: Path) -> list[DocChunk]:
    chunks = list(load_chunks(root / DOCS_DIR))
    get_run_logger().info("Split the docs into %d sections", len(chunks))
    return chunks


@task(cache_policy=NO_CACHE)
def write_index(chunks: list[DocChunk], commit: str) -> int:
    url = get_settings().database_url  # add .get_secret_value() if it's a SecretStr
    with psycopg.connect(url) as conn:
        ensure_docs_schema(conn)
        count = rebuild_index(conn, FastEmbedder(), chunks, commit)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("VACUUM ANALYZE search.doc_chunks")
    return count


@flow(name="index-docs")
def index_docs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        commit = fetch_docs(root)
        count = write_index(chunk_docs(root), commit)
    get_run_logger().info("Indexed %d sections from kubernetes/website@%s", count, commit[:8])


if __name__ == "__main__":
    index_docs()
