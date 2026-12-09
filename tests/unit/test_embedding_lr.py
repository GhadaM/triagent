"""Tests for the embeddings classifier, with a fake embedder instead of a real model."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tests.unit.test_baseline import LABELS, make_examples
from triagent.models.baseline import BaselineModel
from triagent.models.embedding_lr import EmbeddingModel, train_embedding_model
from triagent.models.labels import Split

VOCAB = ["kubelet", "crash", "pod", "node", "volume", "pvc", "storage", "slow", "mount", "fails"]


class FakeEmbedder:
    """Counts a few keywords: enough signal to learn, no model download."""

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return np.array([[text.count(w) for w in VOCAB] for text in texts], dtype=np.float32)


def trained() -> tuple[EmbeddingModel, dict[str, float]]:
    split = Split(train=make_examples(20), val=make_examples(5), test=make_examples(5))
    model, _, test_metrics = train_embedding_model(split, LABELS, FakeEmbedder())
    return model, test_metrics


def test_learns_clear_patterns() -> None:
    _, test_metrics = trained()

    assert test_metrics["macro_f1"] > 0.9


def test_classify_uses_the_embedder() -> None:
    model, _ = trained()
    labels = [score.label for score in model.classify("pvc volume mount is slow")]

    assert "sig/storage" in labels
    assert "sig/node" not in labels


def test_saved_model_drops_the_embedder(tmp_path: Path) -> None:
    model, _ = trained()
    path = tmp_path / "embeddings.joblib"
    model.save(path)

    loaded = BaselineModel.load(path)

    assert isinstance(loaded, EmbeddingModel)
    assert loaded._embedder is None
    loaded._embedder = FakeEmbedder()
    assert loaded.classify("kubelet crash") == model.classify("kubelet crash")
