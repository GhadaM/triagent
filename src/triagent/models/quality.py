"""Quality gate: a candidate model must not be worse than the champion on test macro F1.

CI cannot pull the training data (the DVC remote is local), so the gate compares the
metrics files that training writes and that are committed with the change.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import f1_score

CHAMPION_PATH = Path("reports/champion_metrics.json")
CANDIDATE_PATH = Path("reports/candidate_metrics.json")
GATE_METRIC = "macro_f1"
TOLERANCE = 0.01

Metric = Callable[[NDArray[np.int_], NDArray[np.int_]], float]


def macro_f1(y_true: NDArray[np.int_], y_pred: NDArray[np.int_]) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def bootstrap_ci(
    y_true: NDArray[np.int_],
    y_pred: NDArray[np.int_],
    metric: Metric = macro_f1,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap: resample test issues with replacement and recompute the metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_resamples)
    for i in range(n_resamples):
        rows = rng.integers(0, n, size=n)
        scores[i] = metric(y_true[rows], y_pred[rows])
    tail = (1 - confidence) / 2
    low, high = np.quantile(scores, [tail, 1 - tail])
    return float(low), float(high)


@dataclass(frozen=True)
class GateResult:
    passed: bool
    message: str


def check(
    candidate: dict[str, Any], champion: dict[str, Any], tolerance: float = TOLERANCE
) -> GateResult:
    """Pass if the candidate's test macro F1 is at most `tolerance` below the champion's."""
    new = float(candidate["test_metrics"][GATE_METRIC])
    old = float(champion["test_metrics"][GATE_METRIC])
    passed = new >= old - tolerance
    lines = [
        f"{'PASS' if passed else 'FAIL'}: candidate {GATE_METRIC} {new:.3f} "
        f"vs champion {old:.3f} (difference {new - old:+.3f}, allowed drop {tolerance})"
    ]
    for name, metrics in (("candidate", candidate), ("champion", champion)):
        ci = metrics.get("test_macro_f1_ci95")
        if ci:
            lines.append(f"  {name} 95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
    if candidate.get("data_md5") != champion.get("data_md5"):
        lines.append("Warning: candidate and champion were trained on different data snapshots.")
    return GateResult(passed, "\n".join(lines))


def load_metrics(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def write_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
