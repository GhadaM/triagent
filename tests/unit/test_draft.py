from triagent.agent.draft import build_user_message, draft_comment, guard_links, prow_commands
from triagent.agent.llm import Completion
from triagent.models.baseline import LabelScore
from triagent.search.issues import Match

DUP = Match(
    141200,
    "GPU test flakes",
    "https://github.com/kubernetes/kubernetes/issues/141200",
    "open",
    0.03,
)


class FakeChat:
    def __init__(self, text: str) -> None:
        self.text = text
        self.messages: list[str] = []

    def complete(self, system: str, user: str) -> Completion:
        self.messages.append(user)
        return Completion(self.text, "fake", 10, 5, 0.1)


def test_guard_keeps_given_links_and_removes_invented_ones() -> None:
    text = f"See [#141200]({DUP.url}), [docs](https://kubernetes.io/fake) or https://example.com/x."
    clean, removed = guard_links(text, {DUP.url})
    assert DUP.url in clean
    assert "docs" in clean and "kubernetes.io/fake" not in clean
    assert clean.endswith("or .")
    assert removed == ["https://kubernetes.io/fake", "https://example.com/x"]


def test_prow_commands_skip_our_other_buckets() -> None:
    labels = [
        LabelScore("kind/bug", 0.9),
        LabelScore("sig/other", 0.6),
        LabelScore("sig/node", 0.8),
    ]
    assert prow_commands(labels) == ["/kind bug", "/sig node"]


def test_draft_appends_commands_and_reports_removed_links() -> None:
    chat = FakeChat("Thanks! Maybe https://evil.example/x is related.")
    draft = draft_comment(chat, 1, "t", "b", [LabelScore("kind/bug", 0.9)], [DUP], [])
    assert draft.text.endswith("/kind bug")
    assert draft.removed_links == ["https://evil.example/x"]
    assert DUP.url in chat.messages[0]


def test_user_message_says_none_when_empty() -> None:
    assert build_user_message(None, "t", None, [], [], []).count("- none") == 3
