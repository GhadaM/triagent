"""Promote the latest candidate to champion: registry alias, served model file, champion metrics.

Usage: uv run --group train python scripts/promote.py
       uv run --group train python scripts/promote.py --force   # skip the quality gate
"""

import argparse
import contextlib
import shutil
import tempfile
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from triagent.models.quality import (
    CANDIDATE_PATH,
    CHAMPION_PATH,
    check,
    load_metrics,
    write_metrics,
)

TRACKING_URI = "sqlite:///mlflow.db"
REGISTRY_NAME = "triagent-classifier"
ALIAS = "champion"
MODEL_ARTIFACT = "model/baseline.joblib"
SERVED_MODEL = Path("models/baseline.joblib")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="promote even if the gate fails")
    args = parser.parse_args()

    candidate = load_metrics(CANDIDATE_PATH)
    if CHAMPION_PATH.exists():
        result = check(candidate, load_metrics(CHAMPION_PATH))
        print(result.message)
        if not result.passed and not args.force:
            raise SystemExit("Not promoted: the candidate fails the quality gate.")

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    run_id = candidate["run_id"]
    with contextlib.suppress(MlflowException):
        client.create_registered_model(REGISTRY_NAME)  # exists after the first promotion
    version = client.create_model_version(
        REGISTRY_NAME, source=f"runs:/{run_id}/model", run_id=run_id
    )
    client.set_registered_model_alias(REGISTRY_NAME, ALIAS, version.version)

    with tempfile.TemporaryDirectory() as tmp:
        local = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=MODEL_ARTIFACT, dst_path=tmp
        )
        SERVED_MODEL.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, SERVED_MODEL)

    write_metrics(CHAMPION_PATH, {**candidate, "registry_version": int(version.version)})
    print(f"Promoted run {run_id[:8]} as {REGISTRY_NAME} v{version.version} (@{ALIAS})")
    print(f"Served model: {SERVED_MODEL}. Commit {CHAMPION_PATH} and restart the API.")


if __name__ == "__main__":
    main()
