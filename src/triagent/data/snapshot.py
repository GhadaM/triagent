"""Snapshot the training mart to Parquet for DVC, and read snapshots back for training."""

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq

from triagent.data.training_data import QUERY, rows_to_split
from triagent.models.labels import Split

SNAPSHOT_PATH = Path("data/training/training_issues.parquet")

SCHEMA = pa.schema(
    [
        ("issue_number", pa.int64()),
        ("title", pa.string()),
        ("body", pa.string()),
        ("target_labels", pa.list_(pa.string())),
        ("created_at", pa.timestamp("us", tz="UTC")),
        ("split", pa.string()),
    ]
)

_DVC_MD5 = re.compile(r"md5:\s*([0-9a-f]{32})")


def write_snapshot(rows: Iterable[tuple[Any, ...]], path: Path) -> int:
    """Write mart rows to Parquet with a fixed schema. Returns the number of rows."""
    names = SCHEMA.names
    table = pa.Table.from_pylist(
        [dict(zip(names, row, strict=True)) for row in rows], schema=SCHEMA
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return int(table.num_rows)


def export_training_mart(database_url: str, repo: str, path: Path = SNAPSHOT_PATH) -> int:
    """Export train, validation and test rows from the dbt mart."""
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(QUERY, (repo,)).fetchall()
    return write_snapshot(rows, path)


def load_split_from_parquet(path: Path = SNAPSHOT_PATH) -> Split:
    """Read a snapshot back into train, validation and test examples."""
    table = pq.read_table(path)
    columns = [table.column(name).to_pylist() for name in SCHEMA.names]
    return rows_to_split(zip(*columns, strict=True))


def file_md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_info(path: Path = SNAPSHOT_PATH) -> dict[str, str]:
    """The file's hash, the hash DVC recorded, and whether they match."""
    md5 = file_md5(path)
    dvc_file = path.with_name(path.name + ".dvc")
    match = _DVC_MD5.search(dvc_file.read_text()) if dvc_file.exists() else None
    tracked = match.group(1) if match else "none"
    return {"data_md5": md5, "data_dvc_md5": tracked, "data_in_dvc": str(tracked == md5).lower()}
