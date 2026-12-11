"""POST /duplicates: past issues that look like this one (hybrid search)."""

from collections.abc import Iterator
from dataclasses import asdict
from functools import lru_cache
from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, HTTPException
from psycopg.rows import TupleRow

from triagent.api.schemas import DuplicateMatch, DuplicatesRequest, DuplicatesResponse
from triagent.config import get_settings
from triagent.models.embedding_lr import Embedder, FastEmbedder
from triagent.search.issues import find_duplicates

router = APIRouter()


@lru_cache
def get_embedder() -> Embedder:
    """Loaded on the first request, then reused. The model files are baked into the image."""
    return FastEmbedder()


def get_connection() -> Iterator[psycopg.Connection[TupleRow]]:
    url = get_settings().database_url  # add .get_secret_value() if it's a SecretStr
    try:
        conn = psycopg.connect(url, connect_timeout=3)
    except psycopg.OperationalError as error:
        raise HTTPException(status_code=503, detail="Issue index unavailable") from error
    with conn:
        yield conn


@router.post("/duplicates", response_model=DuplicatesResponse)
def duplicates(
    request: DuplicatesRequest,
    conn: Annotated[psycopg.Connection[TupleRow], Depends(get_connection)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
) -> DuplicatesResponse:
    try:
        matches = find_duplicates(
            conn, embedder, request.title, request.body, k=request.k, exclude=request.number
        )
    except psycopg.errors.UndefinedTable as error:
        raise HTTPException(status_code=503, detail="Issue index not built yet") from error
    return DuplicatesResponse(matches=[DuplicateMatch(**asdict(m)) for m in matches])
