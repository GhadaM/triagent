"""Find candidate (issue -> docs page) pairs: issues where a comment links kubernetes.io/docs.

Writes eval/docs_candidates.jsonl. Check each by hand; keep the good ones in eval/docs_pairs.jsonl.

Usage: uv run python scripts/find_docs_pairs.py
"""

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import psycopg

from triagent.config import get_settings

OUT = Path("eval/docs_candidates.jsonl")
DOCS_LINK = re.compile(r"https://kubernetes\.io/docs/[^\s)\]>\"'#?]+")


def github(url: str, token: str) -> Any:
    headers = {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
        return json.load(r)


def main() -> None:
    settings = get_settings()
    if settings.github_token is None:
        raise SystemExit("Set TRIAGENT_GITHUB_TOKEN: GitHub search needs a token")
    repo, token = settings.github_repo, settings.github_token.get_secret_value()
    with psycopg.connect(settings.database_url) as conn:  # .get_secret_value() if SecretStr
        issues: dict[int, str] = {
            row[0]: row[1] or ""
            for row in conn.execute(
                "SELECT DISTINCT ON (issue_number) issue_number, body FROM analytics.stg_issues "
                "ORDER BY issue_number, updated_at DESC"
            )
        }
        pages = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT split_part(url, '#', 1) FROM search.doc_chunks"
            )
        }

    query = urllib.parse.quote(f'repo:{repo} is:issue "kubernetes.io/docs" in:comments')
    found = github(f"https://api.github.com/search/issues?q={query}&per_page=100", token)
    candidates = []
    for item in found["items"]:
        number = item["number"]
        if number not in issues or not item["comments"]:
            continue
        comments = github(f"https://api.github.com/repos/{repo}/issues/{number}/comments", token)
        for comment in comments:
            for link in DOCS_LINK.findall(comment.get("body") or ""):
                page = link.rstrip("/.,") + "/"
                if page in pages and page not in issues[number]:  # not given by the reporter
                    candidates.append({"issue": number, "url": page})
                    break
            else:
                continue
            break

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(c) + "\n" for c in candidates))
    print(f"{len(candidates)} candidates -> {OUT}\n")
    for c in candidates:
        print(f"https://github.com/{repo}/issues/{c['issue']}  ->  {c['url']}")


if __name__ == "__main__":
    main()
