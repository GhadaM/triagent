from triagent.search.issues import (
    MAX_SEARCH_CHARS,
    content_hash,
    issue_url,
    rrf,
    search_text,
    to_pgvector,
)


def test_rrf_rewards_items_ranked_high_in_both_lists() -> None:
    fused = rrf([[1, 2, 3], [3, 1]])
    assert [number for number, _ in fused] == [1, 3, 2]


def test_rrf_of_no_rankings_is_empty() -> None:
    assert rrf([]) == []


def test_search_text_keeps_code_and_is_capped() -> None:
    assert "```panic```" in search_text("Crash", "```panic```")
    assert len(search_text("t", "x" * (MAX_SEARCH_CHARS * 2))) == MAX_SEARCH_CHARS


def test_content_hash_changes_with_the_body() -> None:
    assert content_hash("t", "a") != content_hash("t", "b")
    assert content_hash("t", None) == content_hash("t", "")


def test_to_pgvector_format() -> None:
    assert to_pgvector([0.5, -1.0]) == "[0.500000,-1.000000]"


def test_issue_url() -> None:
    assert (
        issue_url("kubernetes/kubernetes", 42)
        == "https://github.com/kubernetes/kubernetes/issues/42"
    )
