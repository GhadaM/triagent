"""POST /search_docs: Kubernetes documentation sections for a question or an issue."""

from dataclasses import asdict
from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, HTTPException
from psycopg.rows import TupleRow

from triagent.api.duplicates import get_connection, get_embedder
from triagent.api.schemas import DocResult, SearchDocsRequest, SearchDocsResponse
from triagent.models.embedding_lr import Embedder
from triagent.search.docs import search_docs

router = APIRouter()


@router.post("/search_docs", response_model=SearchDocsResponse)
def search_docs_endpoint(
    request: SearchDocsRequest,
    conn: Annotated[psycopg.Connection[TupleRow], Depends(get_connection)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
) -> SearchDocsResponse:
    try:
        matches = search_docs(conn, embedder, request.query, k=request.k)
    except psycopg.errors.UndefinedTable as error:
        raise HTTPException(status_code=503, detail="Docs index not built yet") from error
    return SearchDocsResponse(results=[DocResult(**asdict(m)) for m in matches])
