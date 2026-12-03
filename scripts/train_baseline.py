"""Train the TF-IDF baseline, evaluate it on the test split, and log the run to MLflow.

Usage: uv run --group train python scripts/train_baseline.py --data data/raw/issues_3y.jsonl
"""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import mlflow

from triagent.models.baseline import evaluate, train
from triagent.models.labels import TARGET_LABELS, load_jsonl, prepare, time_split

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "triagent-classifier"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/issues_3y.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("models/baseline.joblib"))
    args = parser.parse_args()

    examples = prepare(load_jsonl(args.data))
    split = time_split(examples)
    labels = list(TARGET_LABELS)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="tfidf-logreg") as run:
        model = train(split.train, split.val, labels)
        model.version = f"tfidf-logreg-{run.info.run_id[:8]}"

        mlflow.log_params(
            {
                "model": "tfidf-logreg",
                "data_file": args.data.name,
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
        val_metrics = evaluate(model, split.val)
        test_metrics = evaluate(model, split.test)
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
