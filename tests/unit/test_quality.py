from pathlib import Path
from typing import Any

import numpy as np
import pytest

from triagent.models.quality import bootstrap_ci, check, load_metrics, macro_f1, write_metrics


def metrics(score: float, data_md5: str = "abc") -> dict[str, Any]:
    return {"data_md5": data_md5, "test_metrics": {"macro_f1": score}}


@pytest.mark.parametrize(
    ("candidate", "passed"), [(0.73, True), (0.72, True), (0.711, True), (0.709, False)]
)
def test_gate_allows_only_small_drops(candidate: float, passed: bool) -> None:
    assert check(metrics(candidate), metrics(0.72)).passed is passed


def test_gate_warns_on_different_data() -> None:
    result = check(metrics(0.72, "new"), metrics(0.72, "old"))
    assert result.passed
    assert "different data" in result.message


def test_bootstrap_ci_of_perfect_predictions_is_one() -> None:
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]] * 10)
    assert bootstrap_ci(y, y, n_resamples=50) == (1.0, 1.0)


def test_bootstrap_ci_contains_the_point_estimate() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=(200, 3))
    y_pred = np.where(rng.random((200, 3)) < 0.8, y_true, 1 - y_true)
    low, high = bootstrap_ci(y_true, y_pred, n_resamples=200)
    assert low < macro_f1(y_true, y_pred) < high


def test_bootstrap_ci_is_reproducible() -> None:
    y = np.array([[1, 0], [0, 1], [1, 1]] * 10)
    pred = np.array([[1, 0], [1, 1], [0, 1]] * 10)
    assert bootstrap_ci(y, pred, n_resamples=50) == bootstrap_ci(y, pred, n_resamples=50)


def test_metrics_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "reports" / "metrics.json"
    write_metrics(path, metrics(0.7))
    assert load_metrics(path) == metrics(0.7)
