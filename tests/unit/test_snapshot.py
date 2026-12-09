"""Tests for Parquet snapshots, without a database."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from triagent.data.snapshot import load_split_from_parquet, snapshot_info, write_snapshot

CREATED = datetime(2026, 1, 1, tzinfo=UTC)
ROWS = [
    (1, "Crash", "boom", ["sig/node"], CREATED, "train"),
    (2, "Slow", "", ["sig/storage", "kind/bug"], CREATED, "test"),
]


def test_snapshot_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "training.parquet"

    assert write_snapshot(ROWS, path) == 2
    split = load_split_from_parquet(path)

    assert [e.number for e in split.train] == [1]
    assert split.train[0].created_at == CREATED
    assert split.test[0].labels == ("kind/bug", "sig/storage")


def test_snapshot_info_detects_untracked_changes(tmp_path: Path) -> None:
    path = tmp_path / "training.parquet"
    write_snapshot(ROWS, path)
    md5 = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    (tmp_path / "training.parquet.dvc").write_text(
        f"outs:\n- md5: {md5}\n  path: training.parquet\n"
    )

    assert snapshot_info(path)["data_in_dvc"] == "true"

    write_snapshot(ROWS[:1], path)  # the data changes after dvc add

    assert snapshot_info(path)["data_in_dvc"] == "false"
