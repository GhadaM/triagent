"""Small, testable helpers for the demo page (no Streamlit imports)."""

import re

_ISSUE_URL = re.compile(r"/issues/(\d+)")


def parse_issue_number(text: str) -> int | None:
    """'142470', '#142470' or a GitHub issue link -> 142470. Anything else -> None."""
    text = text.strip()
    if match := _ISSUE_URL.search(text):
        return int(match.group(1))
    digits = text.lstrip("#")
    return int(digits) if digits.isdigit() else None
