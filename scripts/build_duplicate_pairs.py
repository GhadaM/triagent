"""Build the find_duplicates evaluation set: issues marked as duplicates and their originals.

The original comes from GitHub's "Close as duplicate" link (Issue.duplicateOf, GraphQL) or,
for older issues, from a "duplicate of #N" comment. Keeps pairs whose original is indexed
and older than the duplicate.

Usage: uv run python scripts/build_duplicate_pairs.py
"""

import json
import random
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg

from triagent.config import get_settings
from triagent.search.evaluation import referenced_original

OUT = Path("eval/duplicate_pairs.jsonl")
API = "https://api.github.com"

MARKED_SQL = """
SELECT issue_number, created_at, comment_count
FROM (
    SELECT DISTINCT ON (issue_number) *
    FROM analytics.stg_issues
    ORDER BY issue_number, updated_at DESC
) AS latest
WHERE state_reason = 'duplicate' OR labels ? 'triage/duplicate'
ORDER BY issue_number
"""


def github(url: str, token: str, payload: dict[str, Any] | None = None) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def duplicate_links(repo: str, numbers: list[int], token: str) -> dict[int, int]:
    """Originals picked with GitHub's "Close as duplicate" button, 50 issues per query."""
    owner, name = repo.split("/")
    links: dict[int, int] = {}
    for start in range(0, len(numbers), 50):
        batch = numbers[start : start + 50]
        fields = " ".join(f"i{n}: issue(number: {n}) {{ duplicateOf {{ number }} }}" for n in batch)
        query = f'{{ repository(owner: "{owner}", name: "{name}") {{ {fields} }} }}'
        response = github(f"{API}/graphql", token, {"query": query})
        if "errors" in response:
            raise RuntimeError(response["errors"])
        for n in batch:
            node = response["data"]["repository"][f"i{n}"]
            if node and node["duplicateOf"]:
                links[n] = node["duplicateOf"]["number"]
    return links


def fetch_comments(repo: str, number: int, token: str) -> list[str]:
    bodies: list[str] = []
    page = 1
    while True:
        url = f"{API}/repos/{repo}/issues/{number}/comments?per_page=100&page={page}"
        batch: list[dict[str, Any]] = github(url, token)
        bodies += [c.get("body") or "" for c in batch]
        if len(batch) < 100:
            return bodies
        page += 1


def main() -> None:
    settings = get_settings()
    repo = settings.github_repo
    token = settings.github_token.get_secret_value() if settings.github_token else ""
    with psycopg.connect(settings.database_url) as conn:  # .get_secret_value() if SecretStr
        marked = conn.execute(MARKED_SQL).fetchall()
        indexed: dict[int, datetime] = {
            row[0]: row[1]
            for row in conn.execute("SELECT number, created_at FROM search.issue_index")
        }

    links = duplicate_links(repo, [row[0] for row in marked], token)
    pairs: list[dict[str, Any]] = []
    missed: list[int] = []
    unusable = 0
    for number, created_at, comment_count in marked:
        original, source = links.get(number), "button"
        if original is None and comment_count:
            original = referenced_original(fetch_comments(repo, number, token), repo)
            source = "comment"
        if original is None:
            missed.append(number)
        elif original not in indexed or indexed[original] >= created_at:
            unusable += 1  # a PR, outside our 3 years, or newer than the duplicate
        else:
            pairs.append({"duplicate": number, "original": original, "source": source})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    from_button = sum(p["source"] == "button" for p in pairs)
    base = f"https://github.com/{repo}/issues"
    print(f"Marked as duplicate: {len(marked)}")
    print(f"  no original found:   {len(missed)}")
    print(f"  original not usable: {unusable}")
    print(
        f"  pairs written:       {len(pairs)} ({from_button} button, "
        f"{len(pairs) - from_button} comment) -> {OUT}"
    )
    print("\nSpot-check (is the second really the original?):")
    for pair in random.Random(42).sample(pairs, min(20, len(pairs))):
        print(f"  {base}/{pair['duplicate']}  ->  {base}/{pair['original']}")
    if missed:
        print("\nNo original found:")
        for number in missed:
            print(f"  {base}/{number}")


if __name__ == "__main__":
    main()
