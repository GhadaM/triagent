"""Tests for the Prometheus metrics exposed by the API."""

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY


def sample(name: str, **labels: str) -> float:
    """Current value of a metric sample (0 if it does not exist yet)."""
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_metrics_endpoint_exposes_prometheus_format(client: TestClient) -> None:
    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "triagent_http_requests_total" in response.text


def test_requests_are_counted_by_route_and_status(client: TestClient) -> None:
    before = sample("triagent_http_requests_total", method="GET", path="/health", status="200")
    client.get("/health")
    after = sample("triagent_http_requests_total", method="GET", path="/health", status="200")

    assert after == before + 1


def test_unknown_urls_share_one_label_value(client: TestClient) -> None:
    labels = {"method": "GET", "path": "unmatched", "status": "404"}
    before = sample("triagent_http_requests_total", **labels)
    client.get("/no-such-page-123")
    client.get("/another-missing-page")

    assert sample("triagent_http_requests_total", **labels) == before + 2


def test_503_without_model_is_counted_and_model_gauge_is_zero(client: TestClient) -> None:
    labels = {"method": "POST", "path": "/classify", "status": "503"}
    before = sample("triagent_http_requests_total", **labels)
    client.post("/classify", json={"title": "Kubelet crash"})

    assert sample("triagent_http_requests_total", **labels) == before + 1
    assert sample("triagent_model_loaded") == 0
