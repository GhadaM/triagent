"""Export the training mart to the Parquet snapshot that DVC versions.

Usage: uv run python scripts/snapshot_training_data.py
"""

from triagent.config import get_settings
from triagent.data.snapshot import SNAPSHOT_PATH, export_training_mart


def main() -> None:
    settings = get_settings()
    rows = export_training_mart(settings.database_url, settings.github_repo, SNAPSHOT_PATH)
    print(f"Wrote {rows} rows to {SNAPSHOT_PATH}")
    print(f"Next: uv run dvc add {SNAPSHOT_PATH} && uv run dvc push")


if __name__ == "__main__":
    main()
