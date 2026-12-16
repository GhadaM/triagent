import os
import zlib
from collections.abc import Iterator, Sequence

import numpy as np
import psycopg
import pytest
from numpy.typing import NDArray
from psycopg.rows import TupleRow

from triagent.search.docs import DocChunk, ensure_docs_schema, rebuild_index, search_docs
from triagent.search.issues import EMBEDDING_DIM

pytestmark = pytest.mark.integration

CHUNKS = [
    DocChunk(
        "a~0-0",
        "https://k8s.io/docs/storage/pv/#binding",
        "Persistent Volumes",
        "Binding",
        "A PersistentVolumeClaim stays pending until a matching volume is bound.",
    ),
    DocChunk(
        "b~0-0",
        "https://k8s.io/docs/network/dns/",
        "DNS for Services",
        "",
        "CoreDNS resolves service names inside the cluster.",
    ),
    DocChunk(
        "c~0-0",
        "https://k8s.io/docs/scheduling/affinity/",
        "Node affinity",
        "",
        "Schedule pods on nodes with matching labels.",
    ),
]


class HashEmbedder:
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
        ensure_docs_schema(connection)
        rebuild_index(connection, HashEmbedder(), CHUNKS, "test")
        connection.execute("SET LOCAL enable_indexscan = off")
        yield connection
        connection.rollback()


@pytest.mark.parametrize("mode", ["hybrid", "keyword", "vector"])
def test_finds_the_storage_section(conn: psycopg.Connection[TupleRow], mode: str) -> None:
    matches = search_docs(
        conn,
        HashEmbedder(),
        "PersistentVolumeClaim pending, volume never bound",
        k=2,
        mode=mode,  # type: ignore[arg-type]
    )
    assert matches[0].url == CHUNKS[0].url
