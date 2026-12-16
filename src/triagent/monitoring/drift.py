"""Drift report: recent issues vs the training data, with Evidently.

Columns: the issue text, three simple text features and the champion model's predictions.
"""

import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.exceptions import ConvergenceWarning

from triagent.models.labels import clean_text

warnings.filterwarnings("ignore", category=ConvergenceWarning)

TEXT = "text"
NUMERICAL = ["text_length", "code_blocks", "links", "confidence"]
CATEGORICAL = ["predicted_kind", "predicted_sig"]
_LINK = re.compile(r"https?://")
_TEST_PREFIX = "Value Drift for column "

DRIFT_SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS monitoring;
CREATE TABLE IF NOT EXISTS monitoring.drift_runs (
    run_at timestamptz NOT NULL DEFAULT now(),
    window_days integer NOT NULL,
    current_rows integer NOT NULL,
    reference_rows integer NOT NULL,
    drifted_columns integer NOT NULL,
    drift_share double precision NOT NULL,
    drifted text[] NOT NULL
);
"""


class Predictor(Protocol):
    labels: tuple[str, ...]

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.float64]: ...


@dataclass(frozen=True)
class DriftSummary:
    drifted_columns: int
    drift_share: float
    drifted: list[str]


def text_features(title: str, body: str | None) -> dict[str, Any]:
    raw = body or ""
    text = clean_text(title, raw)
    return {
        TEXT: text,
        "text_length": len(text),
        "code_blocks": raw.count("```") // 2,
        "links": len(_LINK.findall(raw)),
    }


def build_frame(issues: Sequence[tuple[str, str | None]], model: Predictor) -> pd.DataFrame:
    """One row per issue: text, features, predicted kind and team, top confidence."""
    frame = pd.DataFrame([text_features(title, body) for title, body in issues])
    if frame.empty:
        return frame
    probabilities = model.predict_proba(frame[TEXT].tolist())
    labels = list(model.labels)
    kinds = [i for i, label in enumerate(labels) if label.startswith("kind/")]
    sigs = [i for i, label in enumerate(labels) if label.startswith("sig/")]
    frame["predicted_kind"] = [labels[kinds[i]] for i in probabilities[:, kinds].argmax(axis=1)]
    frame["predicted_sig"] = [labels[sigs[i]] for i in probabilities[:, sigs].argmax(axis=1)]
    frame["confidence"] = probabilities.max(axis=1)
    return frame


def summarize(result: dict[str, Any]) -> DriftSummary:
    """Read the drifted-column count and share, and the columns whose drift test failed."""
    count, share = 0, 0.0
    for metric in result["metrics"]:
        if str(metric.get("metric_name", "")).startswith("DriftedColumnsCount"):
            count, share = int(metric["value"]["count"]), float(metric["value"]["share"])
    drifted = [
        test["name"].removeprefix(_TEST_PREFIX)
        for test in result.get("tests", [])
        if test["name"].startswith(_TEST_PREFIX)
        and str(getattr(test["status"], "value", test["status"])) == "FAIL"
    ]
    return DriftSummary(count, share, drifted)


def run_report(reference: pd.DataFrame, current: pd.DataFrame, html_path: Path) -> DriftSummary:
    # Evidently is slow to import, so only when a report actually runs.
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        text_columns=[TEXT], numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL
    )
    snapshot = Report([DataDriftPreset()], include_tests=True).run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))
    return summarize(snapshot.dict())


def summary_markdown(
    summary: DriftSummary, current_rows: int, reference_rows: int, window_days: int, html: Path
) -> str:
    return "\n".join(
        [
            "# Drift report",
            "",
            f"- Current: {current_rows} issues from the last {window_days} days",
            f"- Reference: {reference_rows} held-out test issues",
            f"- Drifted columns: **{summary.drifted_columns}** "
            f"({summary.drift_share:.0%} of columns)",
            f"- Which: {', '.join(summary.drifted) or 'none'}",
            f"- Full report: `{html}`",
        ]
    )
