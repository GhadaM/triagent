import io
import urllib.error
import urllib.request
from typing import Any

import pytest

from triagent.ui.client import ApiError, call_api
from triagent.ui.helpers import parse_issue_number


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("142470", 142470),
        (" #142470 ", 142470),
        ("https://github.com/kubernetes/kubernetes/issues/142470", 142470),
        ("abc", None),
        ("", None),
    ],
)
def test_parse_issue_number(text: str, number: int | None) -> None:
    assert parse_issue_number(text) == number


def test_api_errors_carry_the_api_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        body = io.BytesIO(b'{"detail": "Issue index unavailable"}')
        raise urllib.error.HTTPError("http://api/triage", 503, "x", None, body)  # type: ignore[arg-type]

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(ApiError) as info:
        call_api("http://api", "/triage", {"number": 1})
    assert info.value.status == 503
    assert info.value.detail == "Issue index unavailable"
