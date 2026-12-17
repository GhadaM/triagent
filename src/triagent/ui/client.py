"""Tiny JSON client for the Triagent API (standard library only)."""

import json
import urllib.error
import urllib.request
from typing import Any


class ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def call_api(
    base_url: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 90
) -> Any:
    """GET without a payload, POST with one. HTTP errors become ApiError with the API's detail."""
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    request = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read().decode(errors="ignore")
        try:
            detail = json.loads(body).get("detail", body)
        except ValueError:
            detail = body
        raise ApiError(error.code, str(detail)) from error
