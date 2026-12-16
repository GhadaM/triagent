"""search_docs: hybrid search over the Kubernetes documentation (kubernetes/website)."""

import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.rows import TupleRow

from triagent.models.embedding_lr import Embedder
from triagent.models.labels import clean_text
from triagent.search.issues import CANDIDATES, EMBEDDING_DIM, MAX_TERMS, Mode, rrf, to_pgvector

DOCS_REPO = "https://github.com/kubernetes/website.git"
DOCS_DIR = "content/en/docs"
DOCS_URL = "https://kubernetes.io/docs"
SKIP_DIRS = ("reference/generated", "reference/kubernetes-api", "reference/config-api")
MAX_CHUNK_CHARS = 1_200
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
Connection = psycopg.Connection[TupleRow]

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_TITLE = re.compile(r"^title:\s*[\"']?(.*?)[\"']?\s*$", re.MULTILINE)
_GLOSSARY = re.compile(r"\{\{<\s*glossary_tooltip[^>]*?text=\"([^\"]*)\"[^>]*>\}\}")
_SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HEADING = re.compile(r"^(#{2,3})\s+(.*?)\s*$")
_CUSTOM_ANCHOR = re.compile(r"\s*\{#([\w-]+)\}\s*$")
_URL = re.compile(r"https?://\S+")

DOCS_SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS search;
CREATE TABLE IF NOT EXISTS search.doc_chunks (
    id text PRIMARY KEY,
    url text NOT NULL,
    page_title text NOT NULL,
    heading text NOT NULL,
    body text NOT NULL,
    embedding vector({EMBEDDING_DIM}) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', page_title || ' ' || heading), 'A')
        || setweight(to_tsvector('english', body), 'B')
    ) STORED
);
CREATE INDEX IF NOT EXISTS doc_chunks_tsv ON search.doc_chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS doc_chunks_embedding
    ON search.doc_chunks USING hnsw (embedding vector_cosine_ops);
CREATE TABLE IF NOT EXISTS search.doc_term_stats (
    lexeme text PRIMARY KEY,
    ndoc integer NOT NULL
);
CREATE TABLE IF NOT EXISTS search.doc_index_runs (
    commit text NOT NULL,
    chunks integer NOT NULL,
    indexed_at timestamptz NOT NULL DEFAULT now()
);
"""

INSERT_SQL = """
INSERT INTO search.doc_chunks (id, url, page_title, heading, body, embedding)
VALUES (%(id)s, %(url)s, %(page_title)s, %(heading)s, %(body)s, %(embedding)s::vector)
"""

DOC_TERM_STATS_SQL = """
TRUNCATE search.doc_term_stats;
INSERT INTO search.doc_term_stats (lexeme, ndoc)
SELECT word, ndoc FROM ts_stat('SELECT tsv FROM search.doc_chunks');
"""

DOC_KEYWORD_SQL = """
WITH n AS (SELECT count(*)::float AS docs FROM search.doc_chunks),
terms AS (
    SELECT q.lexeme, ln(n.docs / s.ndoc) AS idf
    FROM unnest(to_tsvector('english', %(text)s)) AS q
    JOIN search.doc_term_stats AS s ON s.lexeme = q.lexeme
    CROSS JOIN n
    WHERE q.lexeme ~ '^[[:alnum:]_]+$'
    ORDER BY s.ndoc, q.lexeme
    LIMIT %(max_terms)s
)
SELECT c.id
FROM search.doc_chunks AS c
JOIN terms AS t ON c.tsv @@ to_tsquery('simple', t.lexeme)
GROUP BY c.id
ORDER BY sum(t.idf) DESC, c.id
LIMIT %(limit)s
"""

DOC_VECTOR_SQL = """
SELECT id FROM search.doc_chunks ORDER BY embedding <=> %(embedding)s::vector LIMIT %(limit)s
"""


@dataclass(frozen=True)
class DocChunk:
    id: str
    url: str
    page_title: str
    heading: str
    text: str


@dataclass(frozen=True)
class DocMatch:
    url: str
    page_title: str
    heading: str
    snippet: str
    score: float


def page_url(relative: Path) -> str:
    """concepts/storage/_index.md -> https://kubernetes.io/docs/concepts/storage/"""
    parts = list(relative.with_suffix("").parts)
    if parts and parts[-1] in ("_index", "index"):
        parts = parts[:-1]
    return f"{DOCS_URL}/{'/'.join(parts)}/" if parts else f"{DOCS_URL}/"


def anchor(heading: str) -> tuple[str, str]:
    """Heading text without a custom {#id}, and its anchor as Hugo builds it."""
    custom = _CUSTOM_ANCHOR.search(heading)
    if custom:
        return heading[: custom.start()].strip(), custom.group(1)
    return heading, re.sub(r"[^\w\- ]", "", heading.lower()).strip().replace(" ", "-")


def clean_markdown(text: str) -> str:
    """Keep glossary words, drop other Hugo shortcodes and HTML comments."""
    text = _GLOSSARY.sub(r"\1", text)
    text = _SHORTCODE.sub(" ", text)
    return _HTML_COMMENT.sub(" ", text)


def _split_long(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    parts: list[str] = []
    current = ""
    for raw in re.split(r"\n\s*\n", text):
        paragraph = raw.strip()
        if not paragraph:
            continue
        if current and len(current) + len(paragraph) + 2 > limit:
            parts.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        parts.append(current)
    return parts


def chunk_page(markdown: str, url: str) -> list[DocChunk]:
    """One chunk per ## or ### section (headings inside code blocks are ignored)."""
    front = _FRONT_MATTER.match(markdown)
    title = _TITLE.search(front.group(1)) if front else None
    page_title = title.group(1) if title else url.rstrip("/").rsplit("/", 1)[-1]
    body = clean_markdown(markdown[front.end() :] if front else markdown)

    sections: list[tuple[str, str, list[str]]] = [(page_title, "", [])]
    in_code = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else _HEADING.match(line)
        if heading:
            text, slug = anchor(heading.group(2))
            sections.append((text, slug, []))
        else:
            sections[-1][2].append(line)

    chunks = []
    for number, (heading_text, slug, lines) in enumerate(sections):
        link = f"{url}#{slug}" if slug else url
        for part_number, part in enumerate(_split_long("\n".join(lines))):
            chunk_id = f"{link}~{number}-{part_number}"
            chunks.append(DocChunk(chunk_id, link, page_title, heading_text, part))
    return chunks


def load_chunks(docs_root: Path) -> Iterator[DocChunk]:
    for path in sorted(docs_root.rglob("*.md")):
        relative = path.relative_to(docs_root)
        if relative.as_posix().startswith(SKIP_DIRS):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        yield from chunk_page(text, page_url(relative))


def clone_docs(target: Path) -> str:
    """Shallow, sparse clone of the English docs into an empty folder. Returns the commit SHA."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
        return done.stdout.strip()

    git("clone", "--depth", "1", "--filter=blob:none", "--sparse", DOCS_REPO, str(target))
    git("-C", str(target), "sparse-checkout", "set", DOCS_DIR)
    return git("-C", str(target), "rev-parse", "HEAD")


def ensure_docs_schema(conn: Connection) -> None:
    conn.execute(DOCS_SCHEMA_SQL)


def rebuild_index(
    conn: Connection, embedder: Embedder, chunks: list[DocChunk], commit: str, batch_size: int = 256
) -> int:
    """Replace the docs index. DELETE (not TRUNCATE) so searches keep working meanwhile."""
    conn.execute("DELETE FROM search.doc_chunks")
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed([f"{c.page_title}: {c.heading}\n{c.text}" for c in batch])
        rows = [
            {
                "id": c.id,
                "url": c.url,
                "page_title": c.page_title,
                "heading": c.heading,
                "body": c.text,
                "embedding": to_pgvector(vector),
            }
            for c, vector in zip(batch, vectors, strict=True)
        ]
        with conn.cursor() as cur:
            cur.executemany(INSERT_SQL, rows)
    conn.execute(DOC_TERM_STATS_SQL)
    conn.execute(
        "INSERT INTO search.doc_index_runs (commit, chunks) VALUES (%s, %s)", (commit, len(chunks))
    )
    return len(chunks)


def docs_query(title: str, body: str | None) -> str:
    """Search text for an issue: cleaned title + body, without URLs (no answer leakage)."""
    return _URL.sub(" ", clean_text(title, body))[:2000]


def search_docs(
    conn: Connection, embedder: Embedder, query: str, k: int = 5, mode: Mode = "vector"
) -> list[DocMatch]:
    """Top-k docs sections for a query, at most one per page."""
    rankings: list[list[str]] = []
    if mode in ("hybrid", "keyword"):
        params = {"text": query, "max_terms": MAX_TERMS, "limit": CANDIDATES}
        rankings.append([r[0] for r in conn.execute(DOC_KEYWORD_SQL, params)])
    if mode in ("hybrid", "vector"):
        vector = embedder.embed([QUERY_PREFIX + query])[0]
        conn.execute("SET hnsw.ef_search = 200")
        conn.execute("SET hnsw.iterative_scan = strict_order")
        params = {"embedding": to_pgvector(vector), "limit": CANDIDATES}
        rankings.append([r[0] for r in conn.execute(DOC_VECTOR_SQL, params)])

    fused = rrf(rankings)
    rows = {
        row[0]: row
        for row in conn.execute(
            "SELECT id, url, page_title, heading, body FROM search.doc_chunks WHERE id = ANY(%s)",
            ([chunk_id for chunk_id, _ in fused],),
        )
    }
    matches: list[DocMatch] = []
    pages: set[str] = set()
    for chunk_id, score in fused:
        _, url, page_title, heading, body = rows[chunk_id]
        page = url.split("#")[0]
        if page in pages:
            continue
        pages.add(page)
        matches.append(DocMatch(url, page_title, heading, body[:300], round(score, 5)))
        if len(matches) == k:
            break
    return matches
