"""Tests for the /classify endpoint, with a small model trained on the fly."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.unit.test_baseline import LABELS, make_examples
from triagent.api.main import app
from triagent.config import Settings, get_settings
from triagent.models.baseline import train


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("models") / "baseline.joblib"
    model = train(make_examples(20), make_examples(5), LABELS)
    model.version = "test-model"
    model.save(path)
    return path


@pytest.fixture
def model_client(model_path: Path) -> Iterator[TestClient]:
    """A client whose app has loaded the test model at startup."""
    settings = Settings(_env_file=None, env="ci", model_path=model_path)
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_classify_returns_labels_and_model_version(model_client: TestClient) -> None:
    response = model_client.post(
        "/classify", json={"title": "PVC volume mount is slow", "body": "storage provisioning"}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["model_version"] == "test-model"
    assert "sig/storage" in [prediction["label"] for prediction in data["labels"]]


def test_classify_rejects_empty_title(model_client: TestClient) -> None:
    response = model_client.post("/classify", json={"title": ""})

    assert response.status_code == 422


def test_classify_without_model_returns_503(client: TestClient) -> None:
    response = client.post("/classify", json={"title": "Kubelet crash"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Model not loaded"}


def test_health_works_without_model(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
