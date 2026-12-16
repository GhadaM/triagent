"""Evaluation helpers for find_duplicates: ground truth parsing and retrieval metrics."""

import re
from collections.abc import Iterable, Sequence

import numpy as np


def duplicate_pattern(repo: str) -> re.Pattern[str]:
    """Matches 'duplicate of #N', 'dupe of owner/repo#N' or a full issue URL."""
    url = re.escape(f"https://github.com/{repo}/issues/")
    short = rf"(?:{re.escape(repo)})?#"
    return re.compile(
        rf"(?:duplicate\s+of|dup(?:e|licate)?\s+of|duplicates)\s*:?\s*(?:{url}|{short})(\d+)",
        re.IGNORECASE,
    )


def referenced_original(comments: Iterable[str], repo: str) -> int | None:
    """The last issue a comment calls this one a duplicate of (maintainers close last)."""
    pattern = duplicate_pattern(repo)
    found = None
    for body in comments:
        for match in pattern.finditer(body):
            found = int(match.group(1))
    return found


def rank_of[Item: (int, str)](target: Item, items: Sequence[Item]) -> int | None:
    return items.index(target) + 1 if target in items else None


def hits_at(ranks: Sequence[int | None], k: int) -> list[float]:
    return [1.0 if rank is not None and rank <= k else 0.0 for rank in ranks]


def reciprocal_ranks(ranks: Sequence[int | None]) -> list[float]:
    return [1 / rank if rank is not None else 0.0 for rank in ranks]


def bootstrap_mean_ci(
    values: Sequence[float], n_resamples: int = 1000, confidence: float = 0.95, seed: int = 42
) -> tuple[float, float]:
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(data, size=(n_resamples, len(data)), replace=True).mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def retrieval_metrics(ranks: Sequence[int | None]) -> dict[str, float]:
    """recall@5, recall@10 and MRR, each with a 95% bootstrap interval."""
    metrics: dict[str, float] = {}
    for name, values in (
        ("recall_at_5", hits_at(ranks, 5)),
        ("recall_at_10", hits_at(ranks, 10)),
        ("mrr", reciprocal_ranks(ranks)),
    ):
        low, high = bootstrap_mean_ci(values)
        metrics |= {name: float(np.mean(values)), f"{name}_ci_low": low, f"{name}_ci_high": high}
    return metrics
