from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from triagent.api import duplicates as duplicates_api
from triagent.api.main import app
from triagent.search.issues import Match


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    def fake_connection() -> Iterator[None]:
        yield None

    def fake_find(*args: Any, **kwargs: Any) -> list[Match]:
        return [Match(1, "Kubelet panics", "https://github.com/k/k/issues/1", "closed", 0.0325)]

    app.dependency_overrides[duplicates_api.get_connection] = fake_connection
    app.dependency_overrides[duplicates_api.get_embedder] = lambda: None
    monkeypatch.setattr(duplicates_api, "find_duplicates", fake_find)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_returns_matches(client: TestClient) -> None:
    response = client.post("/duplicates", json={"title": "kubelet panic"})
    assert response.status_code == 200
    assert response.json()["matches"][0] == {
        "number": 1,
        "title": "Kubelet panics",
        "url": "https://github.com/k/k/issues/1",
        "state": "closed",
        "score": 0.0325,
    }


def test_rejects_too_many_results(client: TestClient) -> None:
    assert client.post("/duplicates", json={"title": "x", "k": 50}).status_code == 422


def test_unreachable_database_gives_503(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise psycopg.OperationalError("down")

    monkeypatch.setattr(psycopg, "connect", refuse)
    app.dependency_overrides[duplicates_api.get_embedder] = lambda: None
    try:
        response = TestClient(app).post("/duplicates", json={"title": "x"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503
