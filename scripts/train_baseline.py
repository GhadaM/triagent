"""Train the TF-IDF baseline, evaluate it on the test split, and log the run to MLflow.

Usage: uv run --group train python scripts/train_baseline.py --data data/raw/issues_3y.jsonl
"""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import mlflow

from triagent.config import get_settings
from triagent.data.snapshot import SNAPSHOT_PATH, load_split_from_parquet, snapshot_info
from triagent.data.training_data import load_split
from triagent.models.baseline import evaluate, to_matrix, train
from triagent.models.labels import TARGET_LABELS, load_jsonl, prepare, time_split
from triagent.models.quality import CANDIDATE_PATH, bootstrap_ci, write_metrics
from triagent.models.tracking import git_state

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "triagent-classifier"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/issues_3y.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("models/baseline.joblib"))
    parser.add_argument("--source", choices=["parquet", "db", "file"], default="parquet")
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT_PATH)
    args = parser.parse_args()

    data_info: dict[str, str] = {}
    if args.source == "parquet":
        split = load_split_from_parquet(args.snapshot)
        data_info = snapshot_info(args.snapshot)
        data_name = str(args.snapshot)
        if data_info["data_in_dvc"] != "true":
            print("Warning: this snapshot is not versioned by DVC; run dvc add first.")
    elif args.source == "db":
        settings = get_settings()
        split = load_split(settings.database_url, settings.github_repo)
        data_name = "analytics.fct_training_issues"
    else:
        split = time_split(prepare(load_jsonl(args.data)))
        data_name = args.data.name
    labels = list(TARGET_LABELS)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="tfidf-logreg") as run:
        model = train(split.train, split.val, labels)
        model.version = f"tfidf-logreg-{run.info.run_id[:8]}"

        mlflow.log_params(
            {
                "model": "tfidf-logreg",
                "data_source": data_name,
                "n_train": len(split.train),
                "n_val": len(split.val),
                "n_test": len(split.test),
                "train_until": f"{split.train[-1].created_at:%Y-%m-%d}",
                "test_from": f"{split.test[0].created_at:%Y-%m-%d}",
                "tfidf_ngram_range": "1-2",
                "tfidf_max_features": 50_000,
                "logreg_class_weight": "balanced",
            }
        )
        mlflow.log_params(data_info)
        mlflow.set_tags(git_state())
        val_metrics = evaluate(model, split.val)
        test_metrics = evaluate(model, split.test)
        y_test = to_matrix(split.test, labels)
        test_pred = model.predict([e.text for e in split.test])
        ci_low, ci_high = bootstrap_ci(y_test, test_pred)
        mlflow.log_metrics({"test_macro_f1_ci_low": ci_low, "test_macro_f1_ci_high": ci_high})
        write_metrics(
            CANDIDATE_PATH,
            {
                "run_id": run.info.run_id,
                "model": model.version,
                "data_md5": data_info["data_md5"],
                "git_commit": git_state()["git_commit"],
                "test_metrics": test_metrics,
                "test_macro_f1_ci95": [ci_low, ci_high],
            },
        )
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        model.save(args.out)
        mlflow.log_artifact(str(args.out), artifact_path="model")
        with tempfile.TemporaryDirectory() as tmp:
            details = Path(tmp) / "training_details.json"
            details.write_text(
                json.dumps(
                    {
                        "thresholds": dict(zip(labels, model.thresholds.tolist(), strict=True)),
                        "train_label_counts": Counter(
                            label for e in split.train for label in e.labels
                        ),
                    },
                    indent=2,
                )
            )
            mlflow.log_artifact(str(details))

    print(f"Model {model.version} saved to {args.out}")
    macro, micro = test_metrics["macro_f1"], test_metrics["micro_f1"]
    print(f"Test macro F1: {macro:.3f}  micro F1: {micro:.3f}")
    for label in labels:
        print(f"  {label:<20} F1 {test_metrics[f'f1/{label}']:.3f}")


if __name__ == "__main__":
    main()
