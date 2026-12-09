"""Baseline classifier: TF-IDF features + one logistic regression per label."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from triagent.models.labels import Example

THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


@dataclass(frozen=True)
class LabelScore:
    label: str
    probability: float


@dataclass
class BaselineModel:
    """A fitted pipeline plus the label order and one decision threshold per label."""

    labels: tuple[str, ...]
    pipeline: Pipeline
    thresholds: NDArray[np.float64]
    version: str = "dev"

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.float64]:
        """Probability of every label for every text, shape (len(texts), len(labels))."""
        return np.asarray(self.pipeline.predict_proba(list(texts)), dtype=np.float64)

    def predict(self, texts: Sequence[str]) -> NDArray[np.int_]:
        """0/1 decision per label, using the tuned thresholds."""
        return (self.predict_proba(texts) >= self.thresholds).astype(np.int_)

    def classify(self, text: str) -> list[LabelScore]:
        """Labels above their threshold for one text, most likely first."""
        probabilities = self.predict_proba([text])[0]
        chosen = [
            LabelScore(label, round(float(p), 4))
            for label, p, t in zip(self.labels, probabilities, self.thresholds, strict=True)
            if p >= t
        ]
        return sorted(chosen, key=lambda score: score.probability, reverse=True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "BaselineModel":
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"{path} does not contain a {cls.__name__}")
        return model


def to_matrix(examples: Sequence[Example], labels: Sequence[str]) -> NDArray[np.int_]:
    """Multi-hot label matrix: one row per example, one column per label."""
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(examples), len(labels)), dtype=np.int_)
    for row, example in enumerate(examples):
        for label in example.labels:
            matrix[row, index[label]] = 1
    return matrix


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=50_000,
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(max_iter=1000, class_weight="balanced"), n_jobs=-1
                ),
            ),
        ]
    )


def tune_thresholds(
    y_true: NDArray[np.int_], probabilities: NDArray[np.float64]
) -> NDArray[np.float64]:
    """For each label, the threshold that maximises F1 on validation data (0.5 if no positives)."""
    thresholds = np.full(y_true.shape[1], 0.5)
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() == 0:
            continue
        scores = [
            f1_score(y_true[:, j], probabilities[:, j] >= t, zero_division=0)
            for t in THRESHOLD_GRID
        ]
        thresholds[j] = THRESHOLD_GRID[int(np.argmax(scores))]
    return thresholds


def train(
    train_set: Sequence[Example], val_set: Sequence[Example], labels: Sequence[str]
) -> BaselineModel:
    """Fit on the training split, tune thresholds on the validation split."""
    pipeline = build_pipeline()
    pipeline.fit([e.text for e in train_set], to_matrix(train_set, labels))
    model = BaselineModel(tuple(labels), pipeline, np.full(len(labels), 0.5))
    val_probabilities = model.predict_proba([e.text for e in val_set])
    model.thresholds = tune_thresholds(to_matrix(val_set, labels), val_probabilities)
    return model


def f1_metrics(
    y_true: NDArray[np.int_], y_pred: NDArray[np.int_], labels: Sequence[str]
) -> dict[str, float]:
    """Macro and micro F1 over all labels, plus F1 per label."""
    metrics = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
    }
    per_label = f1_score(y_true, y_pred, average=None, zero_division=0)
    for label, score in zip(labels, per_label, strict=True):
        metrics[f"f1/{label}"] = float(score)
    return metrics


def evaluate(model: BaselineModel, examples: Sequence[Example]) -> dict[str, float]:
    y_true = to_matrix(examples, model.labels)
    y_pred = model.predict([e.text for e in examples])
    return f1_metrics(y_true, y_pred, model.labels)
