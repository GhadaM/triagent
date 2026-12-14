"""Evaluate find_duplicates on the ground-truth pairs: keyword vs vector vs hybrid.

Logs one MLflow run per mode (experiment triagent-duplicates)
and writes reports/duplicates_eval.json.

Usage: uv run --group train python scripts/evaluate_duplicates.py
"""

import json
from pathlib import Path

import mlflow
import psycopg

from triagent.config import get_settings
from triagent.models.embedding_lr import EMBEDDING_MODEL, FastEmbedder
from triagent.models.tracking import git_state
from triagent.search.evaluation import rank_of, retrieval_metrics
from triagent.search.issues import CANDIDATES, MAX_TERMS, RRF_K, Mode, find_duplicates

PAIRS = Path("eval/duplicate_pairs.jsonl")
REPORT = Path("reports/duplicates_eval.json")
MODES: tuple[Mode, ...] = ("keyword", "vector", "hybrid")
TOP_K = 10

QUERY_SQL = """
SELECT DISTINCT ON (issue_number) issue_number, title, body, created_at
FROM analytics.stg_issues
WHERE issue_number = ANY(%s)
ORDER BY issue_number, updated_at DESC
"""


def main() -> None:
    pairs = [json.loads(line) for line in PAIRS.read_text().splitlines() if line.strip()]
    settings = get_settings()
    embedder = FastEmbedder()
    ranks: dict[str, list[int | None]] = {}
    with psycopg.connect(settings.database_url) as conn:  # .get_secret_value() if SecretStr
        queries = {
            row[0]: row[1:] for row in conn.execute(QUERY_SQL, ([p["duplicate"] for p in pairs],))
        }
        for mode in MODES:
            ranks[mode] = []
            for pair in pairs:
                title, body, created_at = queries[pair["duplicate"]]
                matches = find_duplicates(
                    conn,
                    embedder,
                    title,
                    body,
                    k=TOP_K,
                    before=created_at,
                    exclude=pair["duplicate"],
                    mode=mode,
                )
                ranks[mode].append(rank_of(pair["original"], [m.number for m in matches]))

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("triagent-duplicates")
    report = {}
    for mode in MODES:
        metrics = retrieval_metrics(ranks[mode])
        report[mode] = metrics
        with mlflow.start_run(run_name=f"duplicates-{mode}"):
            mlflow.set_tags(git_state())
            mlflow.log_params(
                {
                    "mode": mode,
                    "n_pairs": len(pairs),
                    "top_k": TOP_K,
                    "rrf_k": RRF_K,
                    "candidates": CANDIDATES,
                    "embedding_model": EMBEDDING_MODEL,
                    "keyword_scoring": "idf-rare-terms",
                    "max_terms": MAX_TERMS,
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

    repo = settings.github_repo
    print("\nDemo candidates (hybrid finds the real original at rank 1):")
    for pair, rank in zip(pairs, ranks["hybrid"], strict=True):
        if rank == 1:
            print(f"  https://github.com/{repo}/issues/{pair['duplicate']}")


if __name__ == "__main__":
    main()
