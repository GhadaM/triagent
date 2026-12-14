import pytest

from triagent.search.evaluation import (
    bootstrap_mean_ci,
    rank_of,
    referenced_original,
    retrieval_metrics,
)

REPO = "kubernetes/kubernetes"


@pytest.mark.parametrize(
    "comment",
    [
        "Duplicate of #123",
        "/close\nthis is a dupe of #123",
        "duplicates kubernetes/kubernetes#123",
        "Duplicate of: https://github.com/kubernetes/kubernetes/issues/123",
    ],
)
def test_finds_the_original(comment: str) -> None:
    assert referenced_original([comment], REPO) == 123


def test_last_reference_wins_and_unrelated_numbers_are_ignored() -> None:
    comments = ["see #5 for context", "duplicate of #7", "actually duplicate of #9"]
    assert referenced_original(comments, REPO) == 9


def test_no_reference() -> None:
    assert referenced_original(["thanks, fixed in #42"], REPO) is None


def test_rank_of() -> None:
    assert rank_of(3, [5, 3, 1]) == 2
    assert rank_of(4, [5, 3, 1]) is None


def test_retrieval_metrics() -> None:
    metrics = retrieval_metrics([1, 2, 7, None])
    assert metrics["recall_at_5"] == 0.5
    assert metrics["recall_at_10"] == 0.75
    assert metrics["mrr"] == pytest.approx((1 + 0.5 + 1 / 7) / 4)


def test_bootstrap_of_constant_values() -> None:
    assert bootstrap_mean_ci([1.0, 1.0, 1.0]) == (1.0, 1.0)
