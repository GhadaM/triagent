from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from triagent.monitoring.drift import DriftSummary, build_frame, summarize, text_features


class FakeModel:
    labels: tuple[str, ...] = ("kind/bug", "kind/flake", "sig/node", "sig/storage")

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.float64]:
        return np.array([[0.9, 0.1, 0.2, 0.7]] * len(texts))


def test_text_features_count_code_blocks_and_links() -> None:
    features = text_features("Crash", "see https://a.b and http://c.d\n```\nlog line\n```")
    assert features["code_blocks"] == 1
    assert features["links"] == 2
    assert "log line" not in features["text"]


def test_build_frame_adds_kind_team_and_confidence() -> None:
    frame = build_frame([("a", "b"), ("c", None)], FakeModel())
    assert frame["predicted_kind"].tolist() == ["kind/bug", "kind/bug"]
    assert frame["predicted_sig"].tolist() == ["sig/storage", "sig/storage"]
    assert frame["confidence"].tolist() == [0.9, 0.9]


def test_build_frame_of_nothing_is_empty() -> None:
    assert build_frame([], FakeModel()).empty


def test_summarize_reads_count_share_and_failed_columns() -> None:
    result = {
        "metrics": [
            {"metric_name": "DriftedColumnsCount", "value": {"count": 2.0, "share": 0.25}},
            {"metric_name": "ValueDrift", "value": 0.8},
        ],
        "tests": [
            {"name": "Share of Drifted Columns: Less 0.500", "status": "SUCCESS"},
            {"name": "Value Drift for column text", "status": "FAIL"},
            {"name": "Value Drift for column links", "status": "SUCCESS"},
        ],
    }
    assert summarize(result) == DriftSummary(2, 0.25, ["text"])
