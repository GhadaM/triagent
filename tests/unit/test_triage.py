import pytest

from triagent.agent.llm import Completion
from triagent.agent.triage import IssueInput, run_triage
from triagent.models.baseline import LabelScore
from triagent.search.issues import Match

DUP = Match(1, "Kubelet panics", "https://github.com/k/k/issues/1", "closed", 0.03)
ISSUE = IssueInput("Kubelet crash", "panic", 2)


class FakeChat:
    def complete(self, system: str, user: str) -> Completion:
        return Completion("Thanks for the report.", "fake", 10, 5, 0.1)


class BrokenChat:
    def complete(self, system: str, user: str) -> Completion:
        raise TimeoutError


def labels(title: str, body: str | None) -> list[LabelScore]:
    return [LabelScore("kind/bug", 0.9)]


def test_runs_the_tools_in_order() -> None:
    result = run_triage(ISSUE, labels, lambda i: [DUP], None, FakeChat())
    assert [s.tool for s in result.steps] == ["classify", "find_duplicates", "draft_comment"]
    assert result.draft is not None and result.draft.endswith("/kind bug")
    assert result.warnings == []


def test_llm_failure_keeps_labels_and_duplicates() -> None:
    result = run_triage(ISSUE, labels, lambda i: [DUP], None, BrokenChat())
    assert result.draft is None and result.llm_error
    assert result.labels and result.duplicates
    assert "draft_comment failed: TimeoutError" in result.warnings


def test_no_llm_configured() -> None:
    result = run_triage(ISSUE, labels, lambda i: [DUP], None, None)
    assert result.draft is None
    assert "No LLM configured: draft skipped" in result.warnings


def test_failing_tool_does_not_stop_triage() -> None:
    def broken(issue: IssueInput) -> list[Match]:
        raise ConnectionError

    result = run_triage(ISSUE, labels, broken, None, FakeChat())
    assert result.duplicates == []
    assert [s.ok for s in result.steps] == [True, False, True]
    assert result.draft is not None


@pytest.mark.parametrize("fails", [False, True])
def test_every_step_is_timed(fails: bool) -> None:
    chat = BrokenChat() if fails else FakeChat()
    result = run_triage(ISSUE, labels, lambda i: [DUP], None, chat)
    assert all(step.ms >= 0 for step in result.steps)
