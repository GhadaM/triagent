"""Train the embeddings + logistic regression classifier on the DVC snapshot, logged to MLflow.

Usage: uv run --group train python scripts/train_embeddings.py
"""

import argparse
import json
import tempfile
from pathlib import Path

import mlflow

from triagent.data.snapshot import SNAPSHOT_PATH, load_split_from_parquet, snapshot_info
from triagent.models.baseline import to_matrix
from triagent.models.embedding_lr import EMBEDDING_MODEL, FastEmbedder, train_embedding_model
from triagent.models.labels import TARGET_LABELS
from triagent.models.quality import bootstrap_ci
from triagent.models.tracking import git_state

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "triagent-classifier"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT_PATH)
    parser.add_argument("--out", type=Path, default=Path("models/embeddings.joblib"))
    args = parser.parse_args()

    split = load_split_from_parquet(args.snapshot)
    data_info = snapshot_info(args.snapshot)
    if data_info["data_in_dvc"] != "true":
        print("Warning: this snapshot is not versioned by DVC; run dvc add first.")
    labels = list(TARGET_LABELS)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="embeddings-logreg") as run:
        print("Embedding issues (a few minutes on CPU; the model downloads on first use)...")
        model, val_metrics, test_metrics = train_embedding_model(split, labels, FastEmbedder())
        y_test = to_matrix(split.test, labels)
        test_pred = model.predict([e.text for e in split.test])
        ci_low, ci_high = bootstrap_ci(y_test, test_pred)
        mlflow.log_metrics({"test_macro_f1_ci_low": ci_low, "test_macro_f1_ci_high": ci_high})
        print(f"Test macro F1 95% CI: [{ci_low:.3f}, {ci_high:.3f}]")
        model.version = f"embeddings-logreg-{run.info.run_id[:8]}"

        mlflow.log_params(
            {
                "model": "embeddings-logreg",
                "embedding_model": EMBEDDING_MODEL,
                "data_source": str(args.snapshot),
                "n_train": len(split.train),
                "n_val": len(split.val),
                "n_test": len(split.test),
                "train_until": f"{split.train[-1].created_at:%Y-%m-%d}",
                "test_from": f"{split.test[0].created_at:%Y-%m-%d}",
                "scaler": "standard",
                "logreg_class_weight": "balanced",
            }
        )
        mlflow.log_params(data_info)
        mlflow.set_tags(git_state())
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        model.save(args.out)
        mlflow.log_artifact(str(args.out), artifact_path="model")
        with tempfile.TemporaryDirectory() as tmp:
            details = Path(tmp) / "thresholds.json"
            details.write_text(
                json.dumps(dict(zip(labels, model.thresholds.tolist(), strict=True)), indent=2)
            )
            mlflow.log_artifact(str(details))

    macro, micro = test_metrics["macro_f1"], test_metrics["micro_f1"]
    print(f"Model {model.version} saved to {args.out}")
    print(f"Test macro F1: {macro:.3f}  micro F1: {micro:.3f}")
    for label in labels:
        print(f"  {label:<20} F1 {test_metrics[f'f1/{label}']:.3f}")


if __name__ == "__main__":
    main()
