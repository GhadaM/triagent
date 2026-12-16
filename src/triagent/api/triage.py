"""POST /triage: classify, find duplicates, (search docs) and draft a comment for one issue."""

import json
import urllib.error
import urllib.request
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Any

import psycopg
from fastapi import APIRouter, Depends, HTTPException
from psycopg.rows import TupleRow

from triagent.agent.draft import DocLink
from triagent.agent.llm import Chat, GroqChat, groq_client
from triagent.agent.prompts import DRAFT_PROMPT_VERSION
from triagent.agent.triage import IssueInput, run_triage
from triagent.api.deps import get_model
from triagent.api.duplicates import get_connection, get_embedder
from triagent.api.metrics import record_llm
from triagent.api.schemas import (
    DocOut,
    DuplicateMatch,
    LabelOut,
    StepOut,
    TriageRequest,
    TriageResponse,
)
from triagent.config import get_settings
from triagent.models.baseline import BaselineModel
from triagent.models.embedding_lr import Embedder
from triagent.models.labels import clean_text
from triagent.search.docs import docs_query, search_docs
from triagent.search.issues import Match, find_duplicates

router = APIRouter()

ISSUE_SQL = """
SELECT title, body, created_at
FROM analytics.stg_issues
WHERE issue_number = %s
ORDER BY updated_at DESC
LIMIT 1
"""


@lru_cache
def get_chat() -> Chat | None:
    settings = get_settings()
    client = groq_client(settings)
    return GroqChat(client, settings.groq_model) if client is not None else None


def fetch_issue(conn: psycopg.Connection[TupleRow], number: int) -> IssueInput:
    """From our warehouse if ingested, otherwise straight from GitHub."""
    row = conn.execute(ISSUE_SQL, (number,)).fetchone()
    if row is not None:
        return IssueInput(row[0], row[1], number, row[2])
    settings = get_settings()
    headers = {"Accept": "application/vnd.github+json"}
    token = settings.github_token.get_secret_value() if settings.github_token else ""
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"https://api.github.com/repos/{settings.github_repo}/issues/{number}"
    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=10) as response:
            data: dict[str, Any] = json.load(response)
    except urllib.error.HTTPError as error:
        raise HTTPException(status_code=404, detail=f"Issue #{number} not found") from error
    except urllib.error.URLError as error:
        raise HTTPException(status_code=503, detail="GitHub unreachable") from error
    if "pull_request" in data:
        raise HTTPException(status_code=422, detail=f"#{number} is a pull request")
    created_at = datetime.fromisoformat(data["created_at"])
    return IssueInput(data["title"], data.get("body"), number, created_at)


@router.post("/triage", response_model=TriageResponse)
def triage(
    request: TriageRequest,
    model: Annotated[BaselineModel, Depends(get_model)],
    conn: Annotated[psycopg.Connection[TupleRow], Depends(get_connection)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    chat: Annotated[Chat | None, Depends(get_chat)],
) -> TriageResponse:
    if request.number is not None:
        issue = fetch_issue(conn, request.number)
    else:
        issue = IssueInput(request.title or "", request.body)

    def duplicates_for(item: IssueInput) -> list[Match]:
        # For a known issue: only what existed on the day it was opened.
        return find_duplicates(
            conn, embedder, item.title, item.body, before=item.created_at, exclude=item.number
        )

    def docs_for(item: IssueInput) -> list[DocLink]:
        matches = search_docs(conn, embedder, docs_query(item.title, item.body), k=3)
        return [
            DocLink(f"{m.page_title}: {m.heading}" if m.heading else m.page_title, m.url)
            for m in matches
        ]

    result = run_triage(
        issue,
        classify=lambda title, body: model.classify(clean_text(title, body)),
        find_duplicates=duplicates_for,
        search_docs=docs_for,
        chat=chat,
    )
    settings = get_settings()
    if chat is not None:
        record_llm(
            settings.groq_model, result.completion, result.llm_error, len(result.removed_links)
        )
    return TriageResponse(
        number=issue.number,
        title=issue.title,
        labels=[LabelOut(label=s.label, probability=s.probability) for s in result.labels],
        duplicates=[DuplicateMatch(**asdict(m)) for m in result.duplicates],
        docs=[DocOut(**asdict(d)) for d in result.docs],
        draft=result.draft,
        removed_links=result.removed_links,
        steps=[StepOut(**asdict(s)) for s in result.steps],
        warnings=result.warnings,
        prompt_version=DRAFT_PROMPT_VERSION,
        llm_model=settings.groq_model if chat is not None else None,
    )
