"""Tests for the TF-IDF baseline, on a small synthetic dataset."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from triagent.models.baseline import BaselineModel, evaluate, to_matrix, train, tune_thresholds
from triagent.models.labels import Example

LABELS = ("kind/bug", "sig/node", "sig/storage")
TEMPLATES = {
    ("kind/bug", "sig/node"): "kubelet crash pod restarts node fails",
    ("sig/storage",): "volume mount pvc storage provisioning slow",
    ("kind/bug", "sig/storage"): "volume mount crash pvc fails",
}


def make_examples(n_per_template: int) -> list[Example]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    examples = []
    for i in range(n_per_template):
        for j, (labels, text) in enumerate(TEMPLATES.items()):
            number = i * len(TEMPLATES) + j
            examples.append(
                Example(number, f"{text} case {i}", labels, start + timedelta(hours=number))
            )
    return examples


@pytest.fixture(scope="module")
def model() -> BaselineModel:
    return train(make_examples(20), make_examples(5), LABELS)


def test_to_matrix() -> None:
    examples = make_examples(1)
    assert to_matrix(examples, LABELS).tolist() == [[1, 1, 0], [0, 0, 1], [1, 0, 1]]


def test_learns_clear_patterns(model: BaselineModel) -> None:
    metrics = evaluate(model, make_examples(5))

    assert metrics["macro_f1"] > 0.9
    assert set(metrics) >= {"micro_f1", "f1/sig/node"}


def test_classify_returns_labels_above_threshold(model: BaselineModel) -> None:
    scores = model.classify("pvc volume mount is slow")
    labels = [score.label for score in scores]

    assert "sig/storage" in labels
    assert "sig/node" not in labels
    assert all(0 <= s.probability <= 1 for s in scores)


def test_tune_thresholds_keeps_default_for_labels_without_positives() -> None:
    y_true = np.array([[1, 0], [0, 0]])
    probabilities = np.array([[0.9, 0.2], [0.1, 0.3]])

    thresholds = tune_thresholds(y_true, probabilities)

    assert thresholds[1] == 0.5
    assert 0.1 < thresholds[0] <= 0.9


def test_save_and_load_round_trip(model: BaselineModel, tmp_path: Path) -> None:
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = BaselineModel.load(path)

    assert loaded.labels == model.labels
    assert loaded.classify("kubelet crash") == model.classify("kubelet crash")
