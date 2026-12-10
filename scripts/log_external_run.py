"""Log a run trained elsewhere (e.g. on Colab) into the local MLflow experiment.

Refuses to log if the run used a different data snapshot than the local one.

Usage: uv run --group train python scripts/log_external_run.py reports/deberta_metrics.json
"""

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow

from triagent.data.snapshot import SNAPSHOT_PATH, file_md5, snapshot_info

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "triagent-classifier"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics_file", type=Path)
    args = parser.parse_args()

    result: dict[str, Any] = json.loads(args.metrics_file.read_text())
    local_md5 = file_md5(SNAPSHOT_PATH)
    if result["data_md5"] != local_md5:
        raise SystemExit(
            f"Data mismatch: the run used {result['data_md5']}, the local snapshot is "
            f"{local_md5}. Check out the matching snapshot with dvc, or retrain."
        )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=result["run_name"]) as run:
        mlflow.set_tags(
            {
                "source": result["source"],
                "git_commit": result["code_commit"],
                "git_dirty": "False",  # Colab installed a clean, fixed commit
                "gpu": result["gpu"],
            }
        )
        mlflow.log_params(snapshot_info(SNAPSHOT_PATH))  # same data keys as the baseline
        mlflow.log_params(
            {
                "model": result["model"],
                "n_train": result["n_train"],
                "n_val": result["n_val"],
                "n_test": result["n_test"],
                "best_epoch": result["best_epoch"],
                "train_minutes": result["train_minutes"],
                **result["params"],
            }
        )

    test = result["test_metrics"]
    print(f"Logged run {run.info.run_id[:8]} ({result['run_name']})")
    print(f"Test macro F1 {test['macro_f1']:.3f} · micro F1 {test['micro_f1']:.3f}")


if __name__ == "__main__":
    main()
