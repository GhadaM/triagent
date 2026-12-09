"""Second classifier: bge-small sentence embeddings + logistic regression per label."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from triagent.models.baseline import BaselineModel, f1_metrics, to_matrix, tune_thresholds
from triagent.models.labels import Example, Split

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]: ...


class FastEmbedder:
    """bge-small through fastembed: ONNX on CPU, no PyTorch."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        from fastembed import TextEmbedding  # only needed when embedding

        cache_dir = Path.home() / ".cache" / "fastembed"
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return np.asarray(list(self._model.embed(list(texts), batch_size=64)), dtype=np.float32)


@dataclass
class EmbeddingModel(BaselineModel):
    """Same interface as the baseline, so the API can serve either one."""

    embedding_model: str = EMBEDDING_MODEL
    _embedder: Embedder | None = field(default=None, repr=False, compare=False)

    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = FastEmbedder(self.embedding_model)
        return self._embedder

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.float64]:
        return self.predict_proba_vectors(self.embedder().embed(texts))

    def predict_proba_vectors(self, vectors: NDArray[np.float32]) -> NDArray[np.float64]:
        return np.asarray(self.pipeline.predict_proba(vectors), dtype=np.float64)

    def predict_vectors(self, vectors: NDArray[np.float32]) -> NDArray[np.int_]:
        return (self.predict_proba_vectors(vectors) >= self.thresholds).astype(np.int_)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_embedder"] = None  # never pickle the ONNX session; it's re-created on first use
        return state


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(max_iter=2000, class_weight="balanced"), n_jobs=-1
                ),
            ),
        ]
    )


def embed_examples(embedder: Embedder, examples: Sequence[Example]) -> NDArray[np.float32]:
    return embedder.embed([e.text for e in examples])


def train_embedding_model(
    split: Split, labels: Sequence[str], embedder: Embedder
) -> tuple[EmbeddingModel, dict[str, float], dict[str, float]]:
    """Embed each split once, fit on train, tune thresholds on val, score val and test."""
    x_train = embed_examples(embedder, split.train)
    x_val = embed_examples(embedder, split.val)
    x_test = embed_examples(embedder, split.test)
    y_train = to_matrix(split.train, labels)
    y_val = to_matrix(split.val, labels)
    y_test = to_matrix(split.test, labels)

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    model = EmbeddingModel(tuple(labels), pipeline, np.full(len(labels), 0.5), _embedder=embedder)
    model.thresholds = tune_thresholds(y_val, model.predict_proba_vectors(x_val))

    val_metrics = f1_metrics(y_val, model.predict_vectors(x_val), labels)
    test_metrics = f1_metrics(y_test, model.predict_vectors(x_test), labels)
    return model, val_metrics, test_metrics
