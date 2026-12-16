"""Evaluate search_docs on hand-checked (issue -> docs page) pairs: keyword vs vector vs hybrid.

Usage: uv run --group train python scripts/evaluate_docs.py
"""

import json
from pathlib import Path

import mlflow
import psycopg

from triagent.config import get_settings
from triagent.models.embedding_lr import EMBEDDING_MODEL, FastEmbedder
from triagent.models.tracking import git_state
from triagent.search.docs import docs_query, search_docs
from triagent.search.evaluation import rank_of, retrieval_metrics
from triagent.search.issues import Mode

PAIRS = Path("eval/docs_pairs.jsonl")
REPORT = Path("reports/docs_eval.json")
MODES: tuple[Mode, ...] = ("keyword", "vector", "hybrid")


def load_pair(line: str) -> tuple[int, str]:
    """Accept {"issue": 123 or an issue URL, "url" or "doc_url": docs page}."""
    pair = json.loads(line)
    number = int(str(pair["issue"]).rstrip("/").rsplit("/", 1)[-1])
    page = (pair.get("url") or pair["doc_url"]).split("#")[0].rstrip("/") + "/"
    return number, page


def main() -> None:
    pairs = [load_pair(line) for line in PAIRS.read_text().splitlines() if line.strip()]
    embedder = FastEmbedder()
    ranks: dict[str, list[int | None]] = {mode: [] for mode in MODES}
    with psycopg.connect(get_settings().database_url) as conn:  # .get_secret_value() if SecretStr
        indexed = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT split_part(url, '#', 1) FROM search.doc_chunks"
            )
        }
        for number, page in pairs:
            row = conn.execute(
                "SELECT title, body FROM analytics.stg_issues WHERE issue_number = %s "
                "ORDER BY updated_at DESC LIMIT 1",
                (number,),
            ).fetchone()
            if row is None:
                print(f"Skipped #{number}: not in our issue data")
                continue
            if page not in indexed:
                print(f"Warning #{number}: {page} is not in the docs index (counts as a miss)")
            for mode in MODES:
                matches = search_docs(conn, embedder, docs_query(row[0], row[1]), k=10, mode=mode)
                pages = [m.url.split("#")[0] for m in matches]
                ranks[mode].append(rank_of(page, pages))

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("triagent-docs")
    report = {mode: retrieval_metrics(ranks[mode]) for mode in MODES}
    for mode, metrics in report.items():
        with mlflow.start_run(run_name=f"docs-{mode}"):
            mlflow.set_tags(git_state())
            mlflow.log_params(
                {
                    "mode": mode,
                    "n_pairs": len(ranks["hybrid"]),
                    "top_k": 10,
                    "embedding_model": EMBEDDING_MODEL,
                }
            )
            mlflow.log_metrics(metrics)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")

    print(f"{len(pairs)} pairs\n{'mode':<8} {'recall@5':>18} {'recall@10':>18} {'MRR':>18}")
    for mode, m in report.items():
        cells = [
            f"{m[n]:.2f} [{m[n + '_ci_low']:.2f}-{m[n + '_ci_high']:.2f}]"
            for n in ("recall_at_5", "recall_at_10", "mrr")
        ]
        print(f"{mode:<8} " + " ".join(f"{c:>18}" for c in cells))


if __name__ == "__main__":
    main()
